/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "config.h"
#include "ucc_team_cache.h"
#include "ucc_team.h"
#include "ucc_context.h"
#include "ucc_service_coll.h"
#include "utils/ucc_malloc.h"
#include "utils/ucc_log.h"
#include "utils/ucc_math.h"
#include "utils/ucc_coll_utils.h"
#include "utils/ucc_compiler_def.h"
#include "utils/khash.h"
#include <inttypes.h>
#include <string.h>

/* Chain head per key */
KHASH_MAP_INIT_INT64(ucc_team_cache_map, ucc_team_t *)
typedef khash_t(ucc_team_cache_map) ucc_team_cache_map_t;

/* Walk the bucket ring headed by @_head; do not unlink @_it inside the loop */
#define UCC_TEAM_CACHE_BUCKET_FOR_EACH(_it, _head)                             \
    for ((_it) = (_head); (_it) != NULL;                                       \
         (_it) = ((_it)->bucket_link.next == &(_head)->bucket_link)            \
                     ? NULL                                                    \
                     : ucc_container_of(                                       \
                           (_it)->bucket_link.next, ucc_team_t, bucket_link))

/* Order must match ucc_team_cache_eviction_policy_t */
const char *ucc_team_cache_eviction_names[] = {
    [UCC_TEAM_CACHE_EVICTION_NONE] = "none",
    [UCC_TEAM_CACHE_EVICTION_FIFO] = "fifo",
    [UCC_TEAM_CACHE_EVICTION_LFU]  = "lfu",
    NULL};

ucc_status_t ucc_team_cache_init(
    ucc_team_cache_t **cache, uint32_t max_size,
    ucc_team_cache_eviction_policy_t eviction, uint32_t disable_linear_check)
{
    ucc_team_cache_t *c;

    c = ucc_calloc(1, sizeof(*c), "ucc_team_cache");
    if (ucc_unlikely(!c)) {
        ucc_error("failed to allocate ucc_team_cache_t");
        return UCC_ERR_NO_MEMORY;
    }

    c->table = kh_init(ucc_team_cache_map);
    if (ucc_unlikely(!c->table)) {
        ucc_error("failed to allocate ucc_team_cache hash table");
        goto err;
    }

    ucc_list_head_init(&c->live);
    ucc_list_head_init(&c->dormant);
    ucc_list_head_init(&c->reserved);
    ucc_list_head_init(&c->pending_destroy);
    ucc_spinlock_init(&c->lock, 0);

    c->max_size             = max_size;
    c->eviction             = eviction;
    c->disable_linear_check = disable_linear_check;

    ucc_debug(
        "team cache created: %p, max_size=%u, eviction=%s, "
        "disable_linear_check=%u",
        (void *)c,
        max_size,
        ucc_team_cache_eviction_names[eviction],
        disable_linear_check);
    *cache = c;
    return UCC_OK;

err:
    ucc_free(c);
    return UCC_ERR_NO_MEMORY;
}

void ucc_team_cache_destroy(ucc_team_cache_t *cache)
{
    if (!cache) {
        return;
    }

    if (cache->size != 0) {
        ucc_debug("team cache %p: destroyed with %u teams still in it",
                  (void *)cache, cache->size);
    }

    if (!ucc_list_is_empty(&cache->pending_destroy)) {
        ucc_debug("team cache %p: destroyed with evicted teams not torn down",
                  (void *)cache);
    }

    /* All teams are quiesced at context destroy, so no vote is in flight */
    ucc_assert(ucc_list_is_empty(&cache->reserved));

    kh_destroy(ucc_team_cache_map, cache->table);
    ucc_spinlock_destroy(&cache->lock);
    ucc_debug("team cache destroyed: %p", (void *)cache);
    ucc_free(cache);
}

void ucc_team_cache_dump_stats(ucc_team_cache_t *cache)
{
    double hit_rate = 0.0;

    if (!cache) {
        return;
    }

    if (cache->stats.lookups > 0) {
        hit_rate = (cache->stats.hits * 100.0) / cache->stats.lookups;
    }

    ucc_info(
        "team cache stats: lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) "
        "misses=%" PRIu64 " inserts=%" PRIu64 " evictions=%" PRIu64,
        cache->stats.lookups,
        cache->stats.hits,
        hit_rate,
        cache->stats.misses,
        cache->stats.inserts,
        cache->stats.evictions);
}

ucc_status_t ucc_team_cache_identity_build(
    const ucc_team_params_t *params, ucc_team_cache_identity_t *identity)
{
    ucc_rank_t  size;
    ucc_rank_t  self_ep;
    ucc_rank_t *members;
    ucc_rank_t  i;
    uint64_t    h;

    if (!(params->mask & UCC_TEAM_PARAM_FIELD_EP_MAP)) {
        ucc_debug("team cache identity: no EP_MAP in params, not cacheable");
        return UCC_ERR_INVALID_PARAM;
    }

    size    = (ucc_rank_t)params->ep_map.ep_num;
    self_ep = (params->mask & UCC_TEAM_PARAM_FIELD_EP) ? (ucc_rank_t)params->ep
                                                       : UCC_RANK_INVALID;

    /* An external id is its own id/tag domain, so it is part of the identity */
    identity->ext_id = ((params->mask & UCC_TEAM_PARAM_FIELD_ID) &&
                        (params->id <= UCC_TEAM_ID_MAX))
                           ? (uint16_t)(((uint16_t)params->id) |
                                        UCC_TEAM_ID_EXTERNAL_BIT)
                           : 0;

    if (size < 1) {
        ucc_debug("team cache identity: empty ep_map");
        return UCC_ERR_INVALID_PARAM;
    }

    members = ucc_malloc(size * sizeof(*members), "team_cache_members");
    if (ucc_unlikely(!members)) {
        ucc_error(
            "failed to allocate %zu bytes for team cache members",
            size * sizeof(*members));
        return UCC_ERR_NO_MEMORY;
    }

    /* Copy the map so the identity never aliases caller-owned storage */
    for (i = 0; i < size; i++) {
        members[i] = ucc_ep_map_eval(params->ep_map, i);
    }

    identity->size            = size;
    identity->self_ep         = self_ep;
    identity->flags           = (params->mask & UCC_TEAM_PARAM_FIELD_FLAGS)
                                    ? params->flags : 0;
    identity->members         = members;
    identity->instance_cookie = 0; /* stamped later by the agreement vote */

    /* ext_id is deliberately not hashed: one bucket per membership and flags */
    /* Only a bucket key: the lookup compares the members themselves */
    h = ucc_hash_fnv1a_64(UCC_HASH_FNV1A_64_INIT, &size, sizeof(size));
    h = ucc_hash_fnv1a_64(h, &self_ep, sizeof(self_ep));
    h = ucc_hash_fnv1a_64(h, &identity->flags, sizeof(identity->flags));
    h = ucc_hash_fnv1a_64(h, members, (size_t)size * sizeof(*members));
    identity->hash = h;

    return UCC_OK;
}

int ucc_team_cache_identity_equal(
    const ucc_team_cache_identity_t *a, const ucc_team_cache_identity_t *b)
{
    return a->ext_id == b->ext_id &&
           ucc_team_cache_identity_equal_membership(a, b);
}

int ucc_team_cache_identity_equal_membership(
    const ucc_team_cache_identity_t *a, const ucc_team_cache_identity_t *b)
{
    if (a->hash != b->hash || a->size != b->size || a->self_ep != b->self_ep ||
        a->flags != b->flags) {
        return 0;
    }
    return memcmp(
               a->members, b->members, (size_t)a->size * sizeof(*a->members)) ==
           0;
}

void ucc_team_cache_identity_free(ucc_team_cache_identity_t *identity)
{
    if (!identity) {
        return;
    }
    ucc_free(identity->members);
    memset(identity, 0, sizeof(*identity));
}

uint64_t ucc_team_cache_next_cookie(ucc_team_cache_t *cache)
{
    uint64_t c = ++cache->cache_gen; /* 0 is the unstamped sentinel */
    if (ucc_unlikely(c == 0)) {
        c = ++cache->cache_gen;
    }
    return c;
}

/* BAND keeps a value lane and its complement lane only if all ranks agree */
static inline void ucc_team_cache_vote_set(uint64_t *v, int lane, uint64_t val)
{
    v[lane]     = val;
    v[lane + 1] = ~val;
}

static inline int ucc_team_cache_vote_agreed(const uint64_t *v, int lane)
{
    return v[lane] == ~v[lane + 1];
}

void ucc_team_cache_vote_fill(
    uint64_t *v, int prepared, ucc_team_cache_action_t action, uint64_t key,
    uint64_t cookie, uint64_t parent_cookie, int is_rank0,
    uint64_t proposed_cookie)
{
    int lane;

    if (!prepared) {
        /* All-ones equality lanes are a BAND no-op */
        v[UCC_TEAM_CACHE_VOTE_PREPARED] = 0;
        for (lane = UCC_TEAM_CACHE_VOTE_ACTION;
             lane < UCC_TEAM_CACHE_VOTE_NEW_COOKIE; lane++) {
            v[lane] = ~(uint64_t)0;
        }
    } else {
        v[UCC_TEAM_CACHE_VOTE_PREPARED] = 1;
        ucc_team_cache_vote_set(v, UCC_TEAM_CACHE_VOTE_ACTION,
                                (uint64_t)action);
        ucc_team_cache_vote_set(v, UCC_TEAM_CACHE_VOTE_KEY, key);
        ucc_team_cache_vote_set(v, UCC_TEAM_CACHE_VOTE_COOKIE, cookie);
        ucc_team_cache_vote_set(v, UCC_TEAM_CACHE_VOTE_PARENT, parent_cookie);
    }
    /* Only rank 0 contributes here, so every member reads its value */
    v[UCC_TEAM_CACHE_VOTE_NEW_COOKIE] = is_rank0 ? proposed_cookie
                                                 : ~(uint64_t)0;
}

ucc_team_cache_action_t ucc_team_cache_vote_result(const uint64_t *v)
{
    if (v[UCC_TEAM_CACHE_VOTE_PREPARED] == 1 &&
        ucc_team_cache_vote_agreed(v, UCC_TEAM_CACHE_VOTE_ACTION) &&
        ucc_team_cache_vote_agreed(v, UCC_TEAM_CACHE_VOTE_KEY) &&
        ucc_team_cache_vote_agreed(v, UCC_TEAM_CACHE_VOTE_COOKIE) &&
        ucc_team_cache_vote_agreed(v, UCC_TEAM_CACHE_VOTE_PARENT)) {
        return (ucc_team_cache_action_t)v[UCC_TEAM_CACHE_VOTE_ACTION];
    }
    return UCC_TEAM_CACHE_ACTION_MISS;
}

uint64_t ucc_team_cache_vote_new_cookie(const uint64_t *v)
{
    return v[UCC_TEAM_CACHE_VOTE_NEW_COOKIE];
}

int ucc_team_cache_is_cacheable(const ucc_team_params_t *params)
{
    /* Any other field is outside the identity, so a reuse could ignore it */
    uint64_t covered = UCC_TEAM_PARAM_FIELD_EP | UCC_TEAM_PARAM_FIELD_EP_RANGE |
                       UCC_TEAM_PARAM_FIELD_TEAM_SIZE |
                       UCC_TEAM_PARAM_FIELD_OOB | UCC_TEAM_PARAM_FIELD_EP_MAP |
                       UCC_TEAM_PARAM_FIELD_ID | UCC_TEAM_PARAM_FIELD_FLAGS;

    /* The vote of such an id would have no key of its own */
    if ((params->mask & UCC_TEAM_PARAM_FIELD_ID) &&
        (params->id > UCC_SERVICE_COLL_KEY_MAX) &&
        (params->id <= UCC_TEAM_ID_MAX)) {
        return 0;
    }
    return (params->mask & ~covered) == 0;
}

/* A cached team is on exactly one of live/dormant/reserved, or on none */

void ucc_team_cache_set_state(ucc_team_cache_t *cache, ucc_team_t *team,
                              ucc_team_cache_state_t state)
{
    if (team->cache_state != UCC_TEAM_CACHE_STATE_NONE) {
        ucc_list_del(&team->cache_link);
    }
    switch (state) {
    case UCC_TEAM_CACHE_STATE_LIVE:
        ucc_list_add_tail(&cache->live, &team->cache_link);
        break;
    case UCC_TEAM_CACHE_STATE_DORMANT:
        ucc_list_add_tail(&cache->dormant, &team->cache_link);
        break;
    case UCC_TEAM_CACHE_STATE_RESERVED:
        /* Stays in the bucket, but no lookup, eviction or drain reaches it */
        ucc_list_add_tail(&cache->reserved, &team->cache_link);
        break;
    default:
        break;
    }
    team->cache_state = state;
}

void ucc_team_cache_table_erase(ucc_team_cache_t *cache, ucc_team_t *team)
{
    ucc_team_cache_map_t *h    = cache->table;
    uint64_t              hash = team->cache_identity.hash;
    khiter_t              k;
    ucc_team_t           *head, *it, *found = NULL;

    /* A team skipped at insert is on no ring, so the erase is a no-op */
    k = kh_get(ucc_team_cache_map, h, hash);
    if (k == kh_end(h)) {
        return;
    }
    head = kh_value(h, k);

    UCC_TEAM_CACHE_BUCKET_FOR_EACH(it, head) {
        if (it == team) {
            found = team;
            break;
        }
    }
    if (!found) {
        return;
    }

    if (team != head) {
        /* Non-head sibling: unlink from the ring, head untouched */
        ucc_list_del(&team->bucket_link);
        ucc_list_head_init(&team->bucket_link);
    } else if (ucc_list_is_empty(&head->bucket_link)) {
        /* Single-entry chain: drop the whole bucket */
        kh_del(ucc_team_cache_map, h, k);
    } else {
        /* Promote the next sibling, preserving ring order */
        ucc_team_t *next = ucc_container_of(
            head->bucket_link.next, ucc_team_t, bucket_link);

        ucc_list_del(&head->bucket_link);
        ucc_list_head_init(&head->bucket_link);
        kh_value(h, k) = next;
    }
    ucc_assert(cache->size > 0);
    cache->size--;
}

/* First team in @id's bucket passing every filter, or NULL; under @lock */
static ucc_team_t *ucc_team_cache_bucket_find(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id,
    int match_ext_id, ucc_team_cache_state_t want_state, int require_derived)
{
    ucc_team_cache_map_t *h = cache->table;
    khiter_t              k;
    ucc_team_t           *head, *team;

    k = kh_get(ucc_team_cache_map, h, id->hash);
    if (k == kh_end(h)) {
        return NULL;
    }
    head = kh_value(h, k);

    UCC_TEAM_CACHE_BUCKET_FOR_EACH(team, head) {
        /* A different ext_id is a different tag domain, not a reuse */
        if (match_ext_id && team->cache_identity.ext_id != id->ext_id) {
            continue;
        }
        if (team->cache_state != want_state) {
            continue;
        }
        /* RESEAT: derived only, never a pool id (the re-key would orphan it),
           and only when every component of the team can re-seat */
        if (require_derived &&
            (!team->is_derived || team->cache_identity.ext_id == 0 ||
             !team->reseat_ok)) {
            continue;
        }
        if (team->cache_identity.size != id->size ||
            team->cache_identity.self_ep != id->self_ep ||
            team->cache_identity.flags != id->flags) {
            continue;
        }
        /* Last, as it walks the member list */
        if (!cache->disable_linear_check &&
            memcmp(team->cache_identity.members, id->members,
                   (size_t)id->size * sizeof(*id->members)) != 0) {
            continue;
        }
        return team;
    }
    return NULL;
}

ucc_team_t *ucc_team_cache_lookup(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id)
{
    ucc_team_t *team;

    cache->stats.lookups++;
    /* A LIVE team already backs a communicator, so match DORMANT only */
    team = ucc_team_cache_bucket_find(
        cache, id, 1, UCC_TEAM_CACHE_STATE_DORMANT, 0);
    if (team) {
        cache->stats.hits++;
        ucc_debug(
            "team cache %p: lookup hit team %p (hash=0x%" PRIx64 ")",
            (void *)cache,
            (void *)team,
            id->hash);
    } else {
        cache->stats.misses++;
        ucc_debug(
            "team cache %p: lookup miss (hash=0x%" PRIx64 ")",
            (void *)cache,
            id->hash);
    }
    return team;
}

ucc_team_t *ucc_team_cache_lookup_live(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id)
{
    /* A derived child's ext_id differs from its parent's, so ignore it */
    return ucc_team_cache_bucket_find(
        cache, id, 0, UCC_TEAM_CACHE_STATE_LIVE, 0);
}

ucc_team_t *ucc_team_cache_lookup_dormant_derived(
    ucc_team_cache_t *cache, const ucc_team_cache_identity_t *id)
{
    /* RESEAT is external-to-external; a pool-id request would re-key to id 0 */
    if (id->ext_id == 0) {
        return NULL;
    }
    /* A drifted cid makes the exact lookup miss, so match membership only */
    return ucc_team_cache_bucket_find(
        cache, id, 0, UCC_TEAM_CACHE_STATE_DORMANT, 1);
}

ucc_status_t ucc_team_cache_insert(ucc_team_cache_t *cache, ucc_team_t *team,
                                   ucc_team_cache_state_t state)
{
    ucc_team_cache_map_t *h    = cache->table;
    uint64_t              hash = team->cache_identity.hash;
    ucc_team_t           *head, *it;
    khiter_t              k;
    int                   ret;

    if (cache->size >= cache->max_size) {
        ucc_debug(
            "team cache %p: full (size=%u, max=%u) - team %p not cached",
            (void *)cache,
            cache->size,
            cache->max_size,
            (void *)team);
        return UCC_OK; /* cache_state stays NONE, so destroy tears it down */
    }

    /* Same-hash teams coexist on one ring, so only a re-insert is refused */
    k = kh_get(ucc_team_cache_map, h, hash);
    if (k != kh_end(h)) {
        head = kh_value(h, k);
        UCC_TEAM_CACHE_BUCKET_FOR_EACH(it, head) {
            if (ucc_team_cache_identity_equal(
                    &it->cache_identity, &team->cache_identity)) {
                ucc_debug(
                    "team cache %p: duplicate identity (hash=0x%" PRIx64
                    ") - team %p not re-inserted",
                    (void *)cache,
                    hash,
                    (void *)team);
                return UCC_OK;
            }
        }

        /* Tail-append: chain order = insertion (collective) order */
        ucc_list_add_tail(&head->bucket_link, &team->bucket_link);
        ucc_debug(
            "team cache %p: chained team %p onto bucket (hash=0x%" PRIx64 ")",
            (void *)cache,
            (void *)team,
            hash);
    } else {
        k = kh_put(ucc_team_cache_map, h, hash, &ret);
        if (ucc_unlikely(ret < 0)) {
            ucc_error(
                "team cache %p: kh_put failed for hash=0x%" PRIx64,
                (void *)cache,
                hash);
            return UCC_ERR_NO_MEMORY;
        }
        /* First team for this key becomes the chain head (self-linked ring) */
        kh_value(h, k) = team;
    }

    ucc_team_cache_set_state(cache, team, state);
    cache->size++;
    cache->stats.inserts++;

    ucc_debug(
        "team cache %p: inserted team %p (hash=0x%" PRIx64 ", size=%u)",
        (void *)cache,
        (void *)team,
        hash,
        cache->size);
    return UCC_OK;
}

ucc_team_t *ucc_team_cache_pick_victim(ucc_team_cache_t *cache)
{
    ucc_team_t *best = NULL;
    ucc_team_t *victim;

    if (ucc_list_is_empty(&cache->dormant)) {
        ucc_debug(
            "team cache %p: no dormant team to evict", (void *)cache);
        return NULL;
    }

    if (cache->eviction == UCC_TEAM_CACHE_EVICTION_LFU) {
        /* Smallest seq_num wins, ties keep the older */
        ucc_list_for_each(victim, &cache->dormant, cache_link) {
            if (best == NULL || victim->seq_num < best->seq_num) {
                best = victim;
            }
        }
        if (best == NULL) {
            return NULL;
        }
        ucc_debug("team cache %p: LFU victim is team %p (seq_num=%u)",
                  (void *)cache, (void *)best, best->seq_num);
        return best;
    }

    /* FIFO: the head of the dormant list was retained first */
    return ucc_list_head(&cache->dormant, ucc_team_t, cache_link);
}

/* Detach @team from the cache table and its list and mark it uncached.
   Callers hold @cache->lock; the identity stays for the caller to free. */
void ucc_team_cache_detach(ucc_team_cache_t *cache, ucc_team_t *team)
{
    ucc_team_cache_table_erase(cache, team);
    ucc_team_cache_set_state(cache, team, UCC_TEAM_CACHE_STATE_NONE);
}

/* Add a freshly built, now ACTIVE team to its context cache */
void ucc_team_cache_admit(ucc_team_t *team)
{
    ucc_context_t    *ctx   = team->contexts[0];
    ucc_team_cache_t *cache = ctx->team_cache;
    int               full;

    team->cache_pending_insert = 0;
    if (cache == NULL) {
        return;
    }
    team->reseat_ok = cache->reseat && team->is_derived &&
                      (ucc_team_cache_caps(team) & UCC_TEAM_CACHE_CAP_RESEAT);

    /* Both take cache->lock, so they must run before the insert below */
    ucc_team_cache_progress_pending(cache);

    ucc_spin_lock(&cache->lock);
    full = (cache->size >= cache->max_size);
    ucc_spin_unlock(&cache->lock);
    if (cache->eviction != UCC_TEAM_CACHE_EVICTION_NONE && full) {
        if (UCC_ERR_NO_RESOURCE == ucc_team_cache_evict_one(cache)) {
            ucc_debug(
                "team cache at pool-safe capacity (size=%u/%u), all entries "
                "live; admitting team %p (hash=0x%" PRIx64 ") un-cached",
                cache->size,
                cache->max_size,
                (void *)team,
                team->cache_identity.hash);
        }
    }

    ucc_spin_lock(&cache->lock);
    if ((UCC_OK ==
         ucc_team_cache_insert(cache, team, UCC_TEAM_CACHE_STATE_LIVE)) &&
        (team->cache_state == UCC_TEAM_CACHE_STATE_LIVE)) {
        ucc_debug("team cache: insert (hash=0x%" PRIx64 ") team %p -> LIVE",
                  team->cache_identity.hash, (void *)team);
    } else if (team->cache_state == UCC_TEAM_CACHE_STATE_NONE) {
        ucc_debug(
            "team cache: insert skipped (hash=0x%" PRIx64 ") team %p stays "
            "uncached",
            team->cache_identity.hash,
            (void *)team);
    }
    ucc_spin_unlock(&cache->lock);
}

void ucc_team_cache_drain(ucc_context_t *context)
{
    ucc_team_cache_t *cache = context->team_cache;
    ucc_team_t       *team, *tmp;

    if (cache == NULL) {
        return;
    }

    /* Context teardown is single threaded, so the walk needs no lock */
    ucc_list_for_each_safe (team, tmp, &cache->dormant, cache_link) {
        ucc_assert(team->cache_state == UCC_TEAM_CACHE_STATE_DORMANT);

        ucc_team_cache_detach(cache, team);

        /* A failure is logged by the teardown, which frees the team anyway */
        while (UCC_INPROGRESS ==
               ucc_team_destroy_single(team, UCC_TEAM_DESTROY_FLAG_FORCE)) {
            ucc_context_progress(context);
        }
    }

    ucc_assert(ucc_list_is_empty(&cache->dormant));

    while (!ucc_list_is_empty(&cache->pending_destroy)) {
        ucc_team_cache_progress_pending(cache);
        if (!ucc_list_is_empty(&cache->pending_destroy)) {
            ucc_context_progress(context);
        }
    }
}

/* Teams are popped under the lock, since a destroy must not run holding it */
void ucc_team_cache_progress_pending(ucc_team_cache_t *cache)
{
    ucc_team_t  *team;
    ucc_status_t status;
    unsigned     pending, i;
    uint16_t     team_id;

    if (cache == NULL) {
        return;
    }

    ucc_spin_lock(&cache->lock);
    pending = (unsigned)ucc_list_length(&cache->pending_destroy);
    ucc_spin_unlock(&cache->lock);

    /* Bounded by the initial count so a re-queued team is not retried here */
    for (i = 0; i < pending; i++) {
        ucc_spin_lock(&cache->lock);
        if (ucc_list_is_empty(&cache->pending_destroy)) {
            ucc_spin_unlock(&cache->lock);
            break;
        }
        team = ucc_list_extract_head(&cache->pending_destroy, ucc_team_t,
                                     cache_link);
        ucc_spin_unlock(&cache->lock);

        team_id = team->id;
        status  = ucc_team_destroy_single(team, UCC_TEAM_DESTROY_FLAG_FORCE);
        if (status == UCC_INPROGRESS) {
            ucc_spin_lock(&cache->lock);
            ucc_list_add_tail(&cache->pending_destroy, &team->cache_link);
            ucc_spin_unlock(&cache->lock);
        } else if (status == UCC_OK) {
            ucc_debug("team cache: evicted team destroy complete "
                      "(UCC_OK, id=%u); team-id pool headroom restored",
                      (unsigned)team_id);
        }
    }
}

unsigned ucc_team_cache_progress_cb(void *arg)
{
    ucc_team_cache_t *cache = arg;

    /* Unlocked peek; a stale read only delays the retry to the next call */
    if (ucc_list_is_empty(&cache->pending_destroy)) {
        return 0;
    }
    ucc_team_cache_progress_pending(cache);
    return 0;
}

ucc_status_t ucc_team_cache_evict_one(ucc_team_cache_t *cache)
{
    ucc_team_t *victim;
    uint64_t    hash;

    ucc_spin_lock(&cache->lock);

    victim = ucc_team_cache_pick_victim(cache);
    if (victim == NULL) {
        ucc_spin_unlock(&cache->lock);
        return UCC_ERR_NO_RESOURCE;
    }
    ucc_assert(victim->cache_state == UCC_TEAM_CACHE_STATE_DORMANT);
    hash = victim->cache_identity.hash;

    ucc_team_cache_detach(cache, victim);
    ucc_list_add_tail(&cache->pending_destroy, &victim->cache_link);
    cache->stats.evictions++;

    ucc_debug(
        "team cache %p: evicting dormant team %p (hash=0x%" PRIx64
        ", size now %u, evictions=%" PRIu64 ")",
        (void *)cache,
        (void *)victim,
        hash,
        cache->size,
        cache->stats.evictions);

    ucc_spin_unlock(&cache->lock);

    ucc_team_cache_progress_pending(cache);
    return UCC_OK;
}
