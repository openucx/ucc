/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "config.h"
#include "ucc_team_cache.h"
#include "ucc_team.h"
#include "ucc_context.h"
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

ucc_status_t ucc_team_cache_init(ucc_team_cache_t **cache, uint32_t max_size,
                                 uint32_t disable_linear_check)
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
    ucc_spinlock_init(&c->lock, 0);

    c->max_size             = max_size;
    c->disable_linear_check = disable_linear_check;

    ucc_debug("team cache created: %p, max_size=%u, disable_linear_check=%u",
              (void *)c, max_size, disable_linear_check);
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

    ucc_debug(
        "team cache stats: lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) "
        "misses=%" PRIu64 " inserts=%" PRIu64,
        cache->stats.lookups,
        cache->stats.hits,
        hit_rate,
        cache->stats.misses,
        cache->stats.inserts);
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

    identity->size    = size;
    identity->self_ep = self_ep;
    identity->flags   = (params->mask & UCC_TEAM_PARAM_FIELD_FLAGS)
                            ? params->flags : 0;
    identity->members = members;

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

int ucc_team_cache_is_cacheable(const ucc_team_params_t *params)
{
    /* Any other field is outside the identity, so a reuse could ignore it */
    uint64_t covered = UCC_TEAM_PARAM_FIELD_EP | UCC_TEAM_PARAM_FIELD_EP_RANGE |
                       UCC_TEAM_PARAM_FIELD_TEAM_SIZE |
                       UCC_TEAM_PARAM_FIELD_OOB | UCC_TEAM_PARAM_FIELD_EP_MAP |
                       UCC_TEAM_PARAM_FIELD_ID | UCC_TEAM_PARAM_FIELD_FLAGS;

    /* A requested id is the same on every member and keeps the id pool free */
    if (!(params->mask & UCC_TEAM_PARAM_FIELD_ID) ||
        (params->id > UCC_TEAM_ID_MAX)) {
        return 0;
    }
    return (params->mask & ~covered) == 0;
}

/* A cached team is on exactly one of live/dormant, or on none */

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
    int match_ext_id, ucc_team_cache_state_t want_state)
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
        cache, id, 1, UCC_TEAM_CACHE_STATE_DORMANT);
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
        cache, id, 0, UCC_TEAM_CACHE_STATE_LIVE);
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

    team->cache_pending_insert = 0;
    ucc_assert(cache != NULL);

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
}
