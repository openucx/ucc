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

/* NONE -> LIVE <-> DORMANT; any state -> NONE on detach. All changed under
   cache->lock. */
typedef enum ucc_team_cache_state {
    UCC_TEAM_CACHE_STATE_NONE    = 0, /* never cached */
    UCC_TEAM_CACHE_STATE_DORMANT = 1, /* cached, no live backing team */
    UCC_TEAM_CACHE_STATE_LIVE    = 2, /* cached, backing one live team */
} ucc_team_cache_state_t;

/* Normalized team identity; @hash covers membership and flags, not @ext_id */
typedef struct ucc_team_cache_identity {
    uint64_t    hash;
    ucc_rank_t  size;
    ucc_rank_t  self_ep;
    uint16_t    ext_id; /* 0 for pool-id teams */
    uint64_t    flags;  /* ucc_team_params_t.flags, 0 when not given */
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
   requested id */
int  ucc_team_cache_is_cacheable(const ucc_team_params_t *params);

typedef enum ucc_team_cache_action {
    UCC_TEAM_CACHE_ACTION_MISS              = 0, /* fresh full build */
    UCC_TEAM_CACHE_ACTION_EXACT_REUSE       = 1, /* re-adopt a DORMANT team */
    UCC_TEAM_CACHE_ACTION_DERIVED_FROM_LIVE = 2, /* derive from a LIVE parent */
} ucc_team_cache_action_t;

typedef struct ucc_team_cache_stats {
    uint64_t lookups;
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
} ucc_team_cache_stats_t;

/* All fields are protected by @lock: a destroy may overlap a lookup. Two team
   creates on one context are serialized by the caller. */
typedef struct ucc_team_cache {
    struct kh_ucc_team_cache_map_s  *table; /* hash -> first team */
    ucc_list_link_t                  live;
    ucc_list_link_t                  dormant;
    ucc_spinlock_t                   lock;
    uint32_t                         max_size;
    uint32_t                         size;
    uint32_t                         disable_linear_check;
    uint32_t                         derived;
    ucc_team_cache_stats_t           stats;
} ucc_team_cache_t;

ucc_status_t ucc_team_cache_init(ucc_team_cache_t **cache, uint32_t max_size,
                                 uint32_t disable_linear_check);

/* Free @cache, which the caller has already drained; may be NULL */
void        ucc_team_cache_destroy(ucc_team_cache_t *cache);

/* Find a DORMANT team by exact identity, or NULL; under @cache->lock */
ucc_team_t *ucc_team_cache_lookup(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id);

/* Find a LIVE team by membership, ignoring ext_id; the derive-create parent */
ucc_team_t *ucc_team_cache_lookup_live(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id);

/* Insert @team in @state; a full cache skips the insert, collisions chain */
ucc_status_t ucc_team_cache_insert(ucc_team_cache_t *cache, ucc_team_t *team,
                                   ucc_team_cache_state_t state);

/* Move @team to the list of @state and record it; under @cache->lock */
void ucc_team_cache_set_state(ucc_team_cache_t *cache, ucc_team_t *team,
                              ucc_team_cache_state_t state);

/* Erase @team from the bucket table and decrement @cache->size */
void ucc_team_cache_table_erase(ucc_team_cache_t *cache, ucc_team_t *team);

/* Detach @team from the table and its list; the caller frees the identity */
void ucc_team_cache_detach(ucc_team_cache_t *cache, ucc_team_t *team);

/* Add a freshly built, now ACTIVE team to its context cache */
void ucc_team_cache_admit(ucc_team_t *team);

/* Destroy every dormant team; call before the CL/TL contexts are destroyed */
void ucc_team_cache_drain(ucc_context_t *context);

/* Log the lookup, hit, miss and insert counters at debug level */
void ucc_team_cache_dump_stats(ucc_team_cache_t *cache);

#endif /* UCC_TEAM_CACHE_H_ */
