/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#ifndef UCC_TEAM_CACHE_H_
#define UCC_TEAM_CACHE_H_

#include "config.h"
#include "ucc/api/ucc.h"
#include "ucc/api/ucc_status.h"
#include "utils/ucc_datastruct.h"
#include "utils/ucc_list.h"
#include "utils/ucc_spinlock.h"
#include <stdint.h>

typedef struct ucc_team    ucc_team_t;
typedef struct ucc_context ucc_context_t;

/* NONE -> LIVE <-> DORMANT -> RESERVED -> LIVE or DORMANT; any state -> NONE on
   detach. All changed under cache->lock. */
typedef enum ucc_team_cache_state {
    UCC_TEAM_CACHE_STATE_NONE     = 0, /* never cached */
    UCC_TEAM_CACHE_STATE_DORMANT  = 1, /* cached, no live backing team */
    UCC_TEAM_CACHE_STATE_RESERVED = 2, /* pinned for an in-flight vote */
    UCC_TEAM_CACHE_STATE_LIVE     = 3, /* cached, backing one live team */
} ucc_team_cache_state_t;

/* Order must match ucc_team_cache_eviction_names[] */
typedef enum ucc_team_cache_eviction_policy {
    UCC_TEAM_CACHE_EVICTION_NONE = 0,
    UCC_TEAM_CACHE_EVICTION_FIFO = 1,
    UCC_TEAM_CACHE_EVICTION_LFU  = 2, /* evict least used, by seq_num */
} ucc_team_cache_eviction_policy_t;

/* UCC_TEAM_CACHE_EVICTION choices, indexed by the enum, NULL terminated */
extern const char *ucc_team_cache_eviction_names[];

/* Normalized team identity; @hash covers membership and flags, not @ext_id */
typedef struct ucc_team_cache_identity {
    uint64_t    hash;
    ucc_rank_t  size;
    ucc_rank_t  self_ep;
    uint16_t    ext_id; /* 0 for pool-id teams */
    uint64_t    flags;  /* ucc_team_params_t.flags, 0 when not given */
    /* Stamp of the adoption, voted on so that ranks prove they picked the
       same team even when RESEAT ignores @ext_id. 0 until a vote stamps it. */
    uint64_t    instance_cookie;
    ucc_rank_t *members; /* heap owned, length == size */
} ucc_team_cache_identity_t;

/* Materialize membership from @params into @identity, which owns its members */
ucc_status_t ucc_team_cache_identity_build(
    const ucc_team_params_t *params, ucc_team_cache_identity_t *identity);

/* Compare membership, flags and ext_id */
int ucc_team_cache_identity_equal(
    const ucc_team_cache_identity_t *a, const ucc_team_cache_identity_t *b);

/* Compare membership and flags, not ext_id */
int ucc_team_cache_identity_equal_membership(
    const ucc_team_cache_identity_t *a, const ucc_team_cache_identity_t *b);

/* Free @identity->members and zero @identity; idempotent */
void ucc_team_cache_identity_free(ucc_team_cache_identity_t *identity);

/* Non-zero if params->mask has only fields the identity covers, among them a
   requested id that can key the vote */
int  ucc_team_cache_is_cacheable(const ucc_team_params_t *params);

typedef enum ucc_team_cache_action {
    UCC_TEAM_CACHE_ACTION_MISS              = 0, /* fresh full build */
    UCC_TEAM_CACHE_ACTION_EXACT_REUSE       = 1, /* re-adopt a DORMANT team */
    UCC_TEAM_CACHE_ACTION_DERIVED_FROM_LIVE = 2, /* derive from a LIVE parent */
    UCC_TEAM_CACHE_ACTION_RESEAT_DERIVED    = 3, /* reseat a DORMANT derived */
} ucc_team_cache_action_t;

/* Lanes of the vote; a value lane is followed by its complement lane */
enum {
    UCC_TEAM_CACHE_VOTE_PREPARED   = 0,
    UCC_TEAM_CACHE_VOTE_ACTION     = 1,
    UCC_TEAM_CACHE_VOTE_KEY        = 3,
    UCC_TEAM_CACHE_VOTE_COOKIE     = 5,
    UCC_TEAM_CACHE_VOTE_PARENT     = 7,
    UCC_TEAM_CACHE_VOTE_NEW_COOKIE = 9, /* from rank 0 only */
    UCC_TEAM_CACHE_VOTE_LANES      = 10
};

/* One cache-action vote: allocated at its post, freed when it completes */
typedef struct ucc_team_cache_vote {
    ucc_team_cache_action_t      local_action; /* this rank's vote */
    struct ucc_service_coll_req *req;
    uint64_t                     in[UCC_TEAM_CACHE_VOTE_LANES];
    uint64_t                     out[UCC_TEAM_CACHE_VOTE_LANES];
    struct ucc_team_artifacts   *derive_artifacts; /* parent pin for a derive */
    uint16_t                     reseat_new_id; /* drifted ext_id, RESEAT */
} ucc_team_cache_vote_t;

/* Fill one rank's vote buffer @v ahead of the UCC_OP_BAND allreduce */
void ucc_team_cache_vote_fill(
    uint64_t *v, int prepared, ucc_team_cache_action_t action, uint64_t key,
    uint64_t cookie, uint64_t parent_cookie, int is_rank0,
    uint64_t proposed_cookie);

/* Agreed action from a BAND reduced vote buffer, or MISS if not unanimous */
ucc_team_cache_action_t ucc_team_cache_vote_result(const uint64_t *v);

/* Team rank 0's proposed instance cookie, from a BAND reduced vote buffer */
uint64_t                ucc_team_cache_vote_new_cookie(const uint64_t *v);

typedef struct ucc_team_cache_stats {
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t inserts;
} ucc_team_cache_stats_t;

/* All fields are protected by @lock: a destroy or an eviction may overlap a
   lookup. Two team creates on one context are serialized by the caller. */
typedef struct ucc_team_cache {
    struct kh_ucc_team_cache_map_s  *table; /* hash -> first team */
    ucc_list_link_t                  live;
    ucc_list_link_t                  dormant; /* head = oldest victim */
    ucc_list_link_t                  reserved;
    /* Its emptiness is peeked without @lock in ucc_team_cache_progress_cb */
    ucc_list_link_t                  pending_destroy;
    ucc_spinlock_t                   lock;
    uint32_t                         max_size;
    uint32_t                         size;
    ucc_team_cache_eviction_policy_t eviction;
    uint32_t                         disable_linear_check;
    uint32_t                         dump_stats;
    uint32_t                         derived;
    uint32_t                         reseat; /* UCC_TEAM_CACHE_RESEAT, off */
    uint32_t                         agreement;
    uint64_t                         cache_gen; /* source of instance cookies */
    ucc_team_cache_stats_t           stats;
} ucc_team_cache_t;

/* Reserve the next instance cookie; team rank 0 only, under @cache->lock */
uint64_t     ucc_team_cache_next_cookie(ucc_team_cache_t *cache);

ucc_status_t ucc_team_cache_init(
    ucc_team_cache_t **cache, uint32_t max_size,
    ucc_team_cache_eviction_policy_t eviction, uint32_t disable_linear_check);

/* Free @cache, which the caller has already drained; may be NULL */
void        ucc_team_cache_destroy(ucc_team_cache_t *cache);

/* Find a DORMANT team by exact identity, or NULL; under @cache->lock */
ucc_team_t *ucc_team_cache_lookup(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id);

/* Find a LIVE team by membership, ignoring ext_id; the derive-create parent */
ucc_team_t *ucc_team_cache_lookup_live(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id);

/* Find a DORMANT derived team by membership only, ignoring ext_id */
ucc_team_t *ucc_team_cache_lookup_dormant_derived(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id);

/* Insert @team in @state; a full cache skips the insert, collisions chain */
ucc_status_t ucc_team_cache_insert(ucc_team_cache_t *cache, ucc_team_t *team,
                                   ucc_team_cache_state_t state);

/* Move @team to the list of @state and record it; under @cache->lock */
void ucc_team_cache_set_state(ucc_team_cache_t *cache, ucc_team_t *team,
                              ucc_team_cache_state_t state);

/* Eviction victim per @cache->eviction, or NULL if no team is dormant */
ucc_team_t *ucc_team_cache_pick_victim(ucc_team_cache_t *cache);

/* Erase @team from the bucket table and decrement @cache->size */
void ucc_team_cache_table_erase(ucc_team_cache_t *cache, ucc_team_t *team);

/* Detach @team from the table and its list; the caller frees the identity */
void ucc_team_cache_detach(ucc_team_cache_t *cache, ucc_team_t *team);

/* Add a freshly built, now ACTIVE team to its context cache */
void ucc_team_cache_admit(ucc_team_t *team);

/* Destroy every dormant team; call before the CL/TL contexts are destroyed */
void ucc_team_cache_drain(ucc_context_t *context);

/* Drive one teardown attempt for each team on the pending-destroy list */
void ucc_team_cache_progress_pending(ucc_team_cache_t *cache);

/* Context progress callback for the above; @arg is the cache */
unsigned ucc_team_cache_progress_cb(void *arg);

/* Move the eviction victim to the pending list and start its teardown */
ucc_status_t ucc_team_cache_evict_one(ucc_team_cache_t *cache);

/* Log hit/miss/eviction counters, for UCC_TEAM_CACHE_DUMP_STATS */
void ucc_team_cache_dump_stats(ucc_team_cache_t *cache);

#endif /* UCC_TEAM_CACHE_H_ */
