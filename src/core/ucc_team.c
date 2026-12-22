/**
 * Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates. 2022.
 *
 * See file LICENSE for terms.
 */

#include "config.h"
#include "ucc_team.h"
#include "ucc_lib.h"
#include "components/cl/ucc_cl.h"
#include "components/tl/ucc_tl.h"
#include "ucc_service_coll.h"
#include <inttypes.h>

static ucc_status_t ucc_team_alloc_id(ucc_team_t *team);
static void ucc_team_release_id(ucc_team_t *team);

ucc_team_artifacts_t *ucc_team_artifacts_alloc(void)
{
    ucc_team_artifacts_t *a;

    a = ucc_calloc(1, sizeof(*a), "team_artifacts");
    if (!a) {
        ucc_error(
            "failed to allocate %zd bytes for team artifacts", sizeof(*a));
        return NULL;
    }
    a->refcount = 1;
    ucc_spinlock_init(&a->lock, 0);
    return a;
}

ucc_team_artifacts_t *ucc_team_artifacts_get(ucc_team_artifacts_t *artifacts)
{
    ucc_assert(artifacts != NULL);
    ucc_spin_lock(&artifacts->lock);
    ucc_assert(artifacts->refcount > 0);
    artifacts->refcount++;
    ucc_spin_unlock(&artifacts->lock);
    return artifacts;
}

void ucc_team_artifacts_put(ucc_team_artifacts_t *artifacts)
{
    int refcount;

    if (!artifacts) {
        return;
    }
    ucc_spin_lock(&artifacts->lock);
    ucc_assert(artifacts->refcount > 0);
    refcount = --artifacts->refcount;
    ucc_spin_unlock(&artifacts->lock);

    if (refcount > 0) {
        return;
    }

    /* ctx_ranks is NULL when ctx_map aliases the caller's ep_map */
    ucc_topo_cleanup(artifacts->topo);
    ucc_free(artifacts->ctx_ranks);
    ucc_spinlock_destroy(&artifacts->lock);
    ucc_free(artifacts);
}

void ucc_copy_team_params(ucc_team_params_t *dst, const ucc_team_params_t *src)
{
    dst->mask = src->mask;
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_ORDERING, ordering);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_OUTSTANDING_COLLS,
                            outstanding_colls);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_EP, ep);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_EP_RANGE, ep_range);
    //TODO do we need to copy ep_list ?
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_TEAM_SIZE,
                            team_size);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_SYNC_TYPE,
                            sync_type);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_OOB, oob);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_P2P_CONN, p2p_conn);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_MEM_PARAMS,
                            mem_params);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_TEAM_PARAM_FIELD_EP_MAP, ep_map);
}

int ucc_team_can_derive_from(const ucc_team_t *parent)
{
    if (parent == NULL || parent->artifacts == NULL) {
        return 0;
    }
    if (parent->state != UCC_TEAM_ACTIVE) {
        return 0;
    }
    /* A built multi-rank ctx_map has ep_num == size, so 0 means unfilled */
    if (parent->size > 1 && parent->artifacts->ctx_map.ep_num == 0) {
        return 0;
    }
    /* A size 1 team never builds a topo, so only require one above that */
    if (parent->size > 1 && parent->artifacts->topo == NULL) {
        return 0;
    }
    return 1;
}

/* What every CL team of @team lets the cache do; none if one cannot tell */
uint32_t ucc_team_cache_caps(ucc_team_t *team)
{
    uint32_t             caps = UCC_TEAM_CACHE_CAP_DORMANT;
    ucc_base_team_attr_t attr;
    int                  i;

    for (i = 0; i < team->n_cl_teams; i++) {
        if (!team->cl_teams[i]) {
            continue;
        }
        if (UCC_OK != UCC_CL_TEAM_IFACE(team->cl_teams[i])
                          ->team.get_attr(&team->cl_teams[i]->super, &attr)) {
            return 0;
        }
        caps &= attr.cache_caps;
    }
    return caps;
}

void ucc_team_init_derived(
    ucc_team_t *team, ucc_team_artifacts_t *held_artifacts)
{
    /* Drop the unused holder create_post made, and consume the caller's ref */
    ucc_team_artifacts_put(team->artifacts);
    team->artifacts  = held_artifacts;
    team->is_derived = 1;

    ucc_debug(
        "team %p: derived-create (shared artifacts %p) - "
        "skipping ADDR_EXCHANGE + topo build",
        (void *)team,
        (void *)team->artifacts);
}

ucc_status_t ucc_team_get_attr(ucc_team_h team, ucc_team_attr_t *team_attr)
{
    uint64_t supported_fields =
        UCC_TEAM_ATTR_FIELD_SIZE | UCC_TEAM_ATTR_FIELD_EP;

    if (team_attr->mask & ~supported_fields) {
        ucc_error("ucc_team_get_attr() is not implemented for specified field");
        return UCC_ERR_NOT_IMPLEMENTED;
    }

    if (team_attr->mask & UCC_TEAM_ATTR_FIELD_SIZE) {
        team_attr->size = team->size;
    }

    if (team_attr->mask & UCC_TEAM_ATTR_FIELD_EP) {
        team_attr->ep = team->rank;
    }

    return UCC_OK;
}

static ucc_status_t ucc_team_create_post_single(ucc_context_t *context,
                                                ucc_team_t *team)
{
    ucc_status_t status;

    if (context->service_team && team->size > 1) {
        /* Use internal service team for OOB, skip OOB if team size is 1 */
        ucc_subset_t subset = {.myrank     = team->rank,
                               .map.ep_num = team->size,
                               .map.type   = UCC_EP_MAP_FULL};
        status = ucc_internal_oob_init(team, subset, &team->bp.params.oob);
        if (UCC_OK != status) {
            return status;
        }
        team->internal_oob = 1;
        team->bp.params.mask |= UCC_TEAM_PARAM_FIELD_OOB;
    }

    /* A team of size > 1 needs an OOB to bootstrap its TL teams (address
       exchange, etc.). It comes either from the
       context service team (above) or from a user-provided team OOB. If
       neither is available - e.g. the service team could not be created
       because tl/ucp failed on some ranks - the team cannot be created. */
    if (team->size > 1 && !(team->bp.params.mask & UCC_TEAM_PARAM_FIELD_OOB)) {
        ucc_error("cannot create team of size %d: no OOB available (context "
                  "service team unavailable and no team OOB provided)",
                  team->size);
        return UCC_ERR_NO_RESOURCE;
    }

    team->cl_teams = ucc_malloc(sizeof(ucc_cl_team_t *) * context->n_cl_ctx);
    if (!team->cl_teams) {
        ucc_error("failed to allocate %zd bytes for cl teams array",
                  sizeof(ucc_cl_team_t *) * context->n_cl_ctx);
        return UCC_ERR_NO_MEMORY;
    }
    team->bp.rank                 = team->rank;
    team->bp.size                 = team->size;
    team->bp.team                 = team;
    team->bp.map.type             = UCC_EP_MAP_FULL;
    team->bp.map.ep_num           = team->size;
    if (team->is_derived) {
        /* The borrowed ctx_map and topo make ADDR_EXCHANGE unnecessary */
        team->state = (team->size > 1) ? UCC_TEAM_SERVICE_TEAM
                                       : UCC_TEAM_CL_CREATE;
    } else {
        team->state = (team->size > 1) ? UCC_TEAM_ADDR_EXCHANGE
                                       : UCC_TEAM_CL_CREATE;
    }
    team->last_team_create_posted = -1;
    return UCC_OK;
}

/* Allocate an unbuilt team; on @id_built the identity MOVES from @id to it.
   On NULL nothing moved: the caller still owns @id and must free it. */
static ucc_team_t *ucc_team_alloc_shell(
    ucc_context_h *contexts, uint32_t num_contexts,
    const ucc_team_params_t *params, ucc_rank_t team_size, ucc_rank_t team_rank,
    int id_built, ucc_team_cache_identity_t *id, ucc_status_t *status_out)
{
    ucc_team_t *team;

    team = ucc_calloc(1, sizeof(ucc_team_t), "ucc_team");
    if (!team) {
        ucc_error(
            "failed to allocate %zd bytes for ucc team", sizeof(ucc_team_t));
        *status_out = UCC_ERR_NO_MEMORY;
        return NULL;
    }
    team->artifacts = ucc_team_artifacts_alloc();
    if (!team->artifacts) {
        ucc_free(team);
        *status_out = UCC_ERR_NO_MEMORY;
        return NULL;
    }
    team->runtime_oob  = params->oob;
    team->num_contexts = num_contexts;
    team->size         = team_size;
    team->rank         = team_rank;
    team->seq_num      = 0;
    if (id_built) {
        team->cache_identity       = *id; /* the caller's id now owns nothing */
        team->cache_pending_insert = 1;
        memset(id, 0, sizeof(*id));
    } else {
        memset(&team->cache_identity, 0, sizeof(team->cache_identity));
        team->cache_pending_insert = 0;
    }
    ucc_list_head_init(&team->flush_list);
    ucc_list_head_init(&team->cache_link);
    ucc_list_head_init(&team->bucket_link);
    team->cache_state = UCC_TEAM_CACHE_STATE_NONE;
    team->contexts    = ucc_malloc(
        sizeof(ucc_context_t *) * num_contexts, "ucc_team_ctx");
    if (!team->contexts) {
        ucc_error(
            "failed to allocate %zd bytes for ucc team contexts array",
            sizeof(ucc_context_t *) * num_contexts);
        ucc_team_cache_identity_free(&team->cache_identity);
        ucc_team_artifacts_put(team->artifacts);
        ucc_free(team);
        *status_out = UCC_ERR_NO_MEMORY;
        return NULL;
    }
    memcpy(team->contexts, contexts, sizeof(ucc_context_t *) * num_contexts);
    ucc_copy_team_params(&team->bp.params, params);
    /* check if user provides team id and if it is not too large */
    if ((params->mask & UCC_TEAM_PARAM_FIELD_ID) &&
        (params->id <= UCC_TEAM_ID_MAX)) {
        team->id = ((uint16_t)params->id) | UCC_TEAM_ID_EXTERNAL_BIT;
    }
    *status_out = UCC_OK;
    return team;
}

/* This rank's reuse choice for @id, under @cache->lock: @team_p is the dormant
   team to adopt, or the live team to derive from, else NULL */
static ucc_team_cache_action_t
ucc_team_cache_classify(ucc_team_cache_t *cache,
                        const ucc_team_cache_identity_t *id,
                        ucc_team_t **team_p)
{
    ucc_team_t *team = ucc_team_cache_lookup(cache, id);

    *team_p = team;
    if (team != NULL) {
        return UCC_TEAM_CACHE_ACTION_EXACT_REUSE;
    }
    /* A live match is a second comm over the same members */
    team = cache->derived ? ucc_team_cache_lookup_live(cache, id) : NULL;
    if ((team != NULL) && ucc_team_can_derive_from(team)) {
        *team_p = team;
        return UCC_TEAM_CACHE_ACTION_DERIVED_FROM_LIVE;
    }
    *team_p = NULL;
    return UCC_TEAM_CACHE_ACTION_MISS;
}

ucc_status_t ucc_team_create_post(ucc_context_h *contexts, uint32_t num_contexts,
                                  const ucc_team_params_t *params,
                                  ucc_team_h *new_team)
{
    uint64_t     team_size = 0;
    uint64_t     team_rank = UINT64_MAX;
    ucc_team_t  *team;
    ucc_status_t status;
    ucc_team_cache_t         *cache    = NULL;
    ucc_team_cache_identity_t id;
    int                       id_built = 0;
    /* Parent pin taken under cache->lock, consumed by ucc_team_init_derived */
    ucc_team_artifacts_t     *derive_artifacts = NULL;
    ucc_team_cache_action_t   action;
    ucc_team_t               *cached;

    if (num_contexts < 1) {
        return UCC_ERR_INVALID_PARAM;
    } else if (num_contexts > 1) {
        ucc_error("team creation from multiple contexts is not supported yet");
        return UCC_ERR_NOT_SUPPORTED;
    }

    if (params->mask & UCC_TEAM_PARAM_FIELD_TEAM_SIZE) {
        team_size = params->team_size;
    }

    if (params->mask & UCC_TEAM_PARAM_FIELD_OOB) {
        if (team_size > 0 && params->oob.n_oob_eps != team_size) {
            ucc_error(
                "inconsistent team_sizes provided as params.team_size %llu "
                "and params.oob.n_oob_eps %llu",
                (unsigned long long)params->team_size,
                (unsigned long long)params->oob.n_oob_eps);
            return UCC_ERR_INVALID_PARAM;
        }
        team_size = params->oob.n_oob_eps;
    }

    if (params->mask & UCC_TEAM_PARAM_FIELD_EP_MAP) {
        if (team_size > 0 && params->ep_map.ep_num != team_size) {
            ucc_error(
                "inconsistent team_sizes provided as params.team_size %llu "
                "and/or params.oob.n_oob_eps %llu and/or ep_map.ep_num %llu",
                (unsigned long long)params->team_size,
                (unsigned long long)params->oob.n_oob_eps,
                (unsigned long long)params->ep_map.ep_num);
            return UCC_ERR_INVALID_PARAM;
        }
        team_size = params->ep_map.ep_num;
    }
    if (team_size < 1) {
        ucc_warn("minimal size of UCC team is 1, provided %llu",
                 (unsigned long long)team_size);
        return UCC_ERR_INVALID_PARAM;
    }

    if ((params->mask & UCC_TEAM_PARAM_FIELD_EP) &&
        (params->mask & UCC_TEAM_PARAM_FIELD_EP_RANGE) &&
        (params->ep_range == UCC_COLLECTIVE_EP_RANGE_CONTIG)) {
        if ((params->mask & UCC_TEAM_PARAM_FIELD_OOB) &&
            (params->oob.oob_ep != params->ep)) {
            ucc_error(
                "inconsistent EP value is provided as params.ep %llu "
                "and params.oob.oob_ep %llu",
                (unsigned long long)params->ep,
                (unsigned long long)params->oob.oob_ep);
            return UCC_ERR_INVALID_PARAM;
        }
        team_rank = params->ep;
    } else if (params->mask & UCC_TEAM_PARAM_FIELD_OOB) {
        team_rank = params->oob.oob_ep;
    }

    if (team_rank == UINT64_MAX) {
        /* Neither EP nor OOB_EP is provided, can't assign the rank */
        ucc_error("either UCC_TEAM_PARAM_FIELD_EP(RANGE) "
                  "or UCC_TEAM_PARAM_FIELD_OOB must be provided");
        return UCC_ERR_INVALID_PARAM;
    }

    if (team_size > (uint64_t)UCC_RANK_MAX) {
        ucc_error("team size is too large: %llu, max supported %u",
                  (unsigned long long)team_size, UCC_RANK_MAX);
        return UCC_ERR_INVALID_PARAM;
    }

    if (team_rank > (uint64_t)UCC_RANK_MAX) {
        ucc_error("team rank is too large: %llu, max supported %u",
                  (unsigned long long)team_rank, UCC_RANK_MAX);
        return UCC_ERR_INVALID_PARAM;
    }

    *new_team = NULL; /* stays NULL on every error below */

    /* The reuse choice is local: members must create and destroy alike */
    cache = ((ucc_context_t *)contexts[0])->team_cache;
    if (cache != NULL && ucc_team_cache_is_cacheable(params)) {
        status = ucc_team_cache_identity_build(params, &id);
        if (status == UCC_OK) {
            id_built = 1;

            /* One lock spans lookup and adopt, so no team is adopted twice */
            ucc_spin_lock(&cache->lock);
            action = ucc_team_cache_classify(cache, &id, &cached);
            if (action == UCC_TEAM_CACHE_ACTION_DERIVED_FROM_LIVE) {
                /* Keep the holder only, never the parent */
                derive_artifacts = ucc_team_artifacts_get(cached->artifacts);
                cached           = NULL;
            } else if (action != UCC_TEAM_CACHE_ACTION_MISS) {
                ucc_team_cache_set_state(cache, cached,
                                         UCC_TEAM_CACHE_STATE_LIVE);
            }
            ucc_spin_unlock(&cache->lock);

            if (cached != NULL) {
                ucc_debug(
                    "team cache: dormant reuse / hit, team %p (hash=0x%" PRIx64
                    ")",
                    (void *)cached,
                    id.hash);
                ucc_team_cache_identity_free(&id);
                *new_team = cached;
                return UCC_OK;
            }
            /* On a miss @id moves onto the new team, to insert once ACTIVE */
        }
    }

    team = ucc_team_alloc_shell(
        contexts,
        num_contexts,
        params,
        team_size,
        team_rank,
        id_built,
        &id,
        &status);
    if (team == NULL) {
        if (id_built) {
            ucc_team_cache_identity_free(&id);
        }
        if (derive_artifacts) { /* release the pinned parent artifacts */
            ucc_team_artifacts_put(derive_artifacts);
        }
        return status;
    }
    /* Before create_post_single reads is_derived */
    if (derive_artifacts != NULL) {
        ucc_team_init_derived(team, derive_artifacts);
    }
    status = ucc_team_create_post_single(contexts[0], team);
    if (status < 0) {
        /* Nobody could destroy a team in this state, so free it here */
        ucc_team_destroy_single(team, 0);
        return status;
    }
    *new_team = team;
    return status;
}

static ucc_status_t ucc_team_create_service_team(ucc_context_t *context,
                                                 ucc_team_t *team)
{
    ucc_status_t status;
    if (context->service_team) {
        /* Global single service team is allocated on ucc_context.
           UCC_INTERNAL_OOB is enabled. Don't need another service team */
        return UCC_OK;
    }
    if (!team->service_team) {
        ucc_base_team_params_t b_params;
        ucc_base_team_t *      b_team;
        status = ucc_tl_context_get(context, "ucp", &context->service_ctx);
        if (UCC_OK != status) {
            ucc_warn("TL UCP context is not available, "
                     "service team can not be created");
            return status;
        }
        memcpy(&b_params, &team->bp, sizeof(ucc_base_team_params_t));
        b_params.scope =
            UCC_CL_LAST + 1; // CORE scope id - never overlaps with CL type
        b_params.scope_id = 0;
        b_params.id       = 0;
        b_params.team     = team;
        b_params.map.type = UCC_EP_MAP_FULL;
        status            = UCC_TL_CTX_IFACE(context->service_ctx)
                     ->team.create_post(&context->service_ctx->super, &b_params,
                                        &b_team);
        if (UCC_OK != status) {
            ucc_error("tl ucp service team create post failed");
            return status;
        }
        team->service_team = ucc_derived_of(b_team, ucc_tl_team_t);
    }
    status = UCC_TL_CTX_IFACE(context->service_ctx)
        ->team.create_test(&team->service_team->super);
    if (status < 0) {
        team->service_team = NULL;
        ucc_error("failed to create service tl ucp team");
    }
    return status;
}

static ucc_status_t ucc_team_create_cls(ucc_context_t *context,
                                        ucc_team_t *team)
{
    ucc_cl_iface_t  *cl_iface;
    ucc_base_team_t *b_team;
    ucc_status_t     status;
    ucc_subset_t     subset;
    int              i;

    if (context->topo && !UCC_TEAM_TOPO(team) && team->size > 1) {
        /* Context->topo is not NULL if any of the enabled CLs
           reported topo_required through the lib_attr */
        subset.map    = UCC_TEAM_CTX_MAP(team);
        subset.myrank = team->rank;
        status = ucc_topo_init(subset, context->topo, &UCC_TEAM_TOPO(team));
        if (UCC_OK != status) {
            ucc_warn("failed to init team topo");
        } else if (team->cache_pending_insert && context->team_cache->derived) {
            /* A derived team may share this topo, so materialize it up front */
            status = ucc_topo_prepare_shared(UCC_TEAM_TOPO(team));
            if (UCC_OK != status) {
                /* Keep the team, but leave it un-shared and lazily filled */
                ucc_debug("team %p is not cached: %s", (void *)team,
                          ucc_status_string(status));
                team->cache_pending_insert = 0;
            }
        }
    }

    if (team->last_team_create_posted >= 0) {
        cl_iface = UCC_CL_CTX_IFACE(context->cl_ctx[team->last_team_create_posted]);
        b_team   = &team->cl_teams[team->last_team_create_posted]->super;
        status   = cl_iface->team.create_test(b_team);
        if (status < 0) {
            team->n_cl_teams--;
            ucc_debug("failed to create CL %s team", cl_iface->super.name);
            cl_iface->team.destroy(b_team);
        } else if (status == UCC_INPROGRESS) {
            return status;
        }
    }

    for (i = team->last_team_create_posted + 1; i < context->n_cl_ctx; i++) {
        cl_iface = UCC_CL_CTX_IFACE(context->cl_ctx[i]);
        status   = cl_iface->team.create_post(&context->cl_ctx[i]->super,
                                              &team->bp, &b_team);
        if (status != UCC_OK) {
            ucc_debug("failed to create CL %s team", cl_iface->super.name);
            continue;
        }
        status = cl_iface->team.create_test(b_team);
        if (status < 0) {
            ucc_debug("failed to create CL %s team", cl_iface->super.name);
            cl_iface->team.destroy(b_team);
            continue;
        }
        team->cl_teams[team->n_cl_teams++] =
            ucc_derived_of(b_team, ucc_cl_team_t);
        if (status == UCC_INPROGRESS) {
            team->last_team_create_posted = i;
            /* workaround to fix oob allgather issue if multiple teams use it
               simultaneously*/
            return UCC_INPROGRESS;
        }
    }
    if (0 == team->n_cl_teams) {
        ucc_error("no CL teams were created");
        return UCC_ERR_NO_MESSAGE;
    }
    return UCC_OK;
}

static inline ucc_status_t ucc_team_exchange(ucc_context_t *context,
                                             ucc_team_t *   team)
{
    ucc_team_oob_coll_t oob = team->runtime_oob;
    ucc_status_t        status;
    ucc_rank_t          i;

    if (!context->addr_storage.storage) {
        /* There is no addresses collected on the context
           (can be, e.g., if user did not pass OOB for ctx
           creation). Need to exchange addresses here */
        return ucc_core_addr_exchange(context, &oob, &team->addr_storage);
    }
    /* We only need to exchange ctx_ranks and build map to ctx array */
    ucc_assert(context->addr_storage.storage != NULL);
    if (team->bp.params.mask & UCC_TEAM_PARAM_FIELD_EP_MAP) {
        if (team->cache_pending_insert) {
            /* A cached team outlives the caller's map, so copy it now */
            if (!UCC_TEAM_CTX_RANKS(team)) {
                UCC_TEAM_CTX_RANKS(team) = ucc_malloc(
                    team->size * sizeof(ucc_rank_t), "ctx_ranks");
                if (!UCC_TEAM_CTX_RANKS(team)) {
                    ucc_error(
                        "failed to allocate %zd bytes for ctx ranks array",
                        team->size * sizeof(ucc_rank_t));
                    return UCC_ERR_NO_MEMORY;
                }
                for (i = 0; i < team->size; i++) {
                    UCC_TEAM_CTX_RANKS(team)[i] =
                        (ucc_rank_t)ucc_ep_map_eval(team->bp.params.ep_map, i);
                }
            }
            UCC_TEAM_CTX_MAP(team) = ucc_ep_map_from_array(
                &UCC_TEAM_CTX_RANKS(team), team->size,
                context->addr_storage.size, 1);
        } else {
            /* The caller's ep_map outlives the team, so aliasing it is safe */
            UCC_TEAM_CTX_MAP(team) = team->bp.params.ep_map;
        }
    } else {
        if (!UCC_TEAM_CTX_RANKS(team)) {
            UCC_TEAM_CTX_RANKS(team) =
                ucc_malloc(team->size * sizeof(ucc_rank_t), "ctx_ranks");
            if (!UCC_TEAM_CTX_RANKS(team)) {
                ucc_error("failed to allocate %zd bytes for ctx ranks array",
                          team->size * sizeof(ucc_rank_t));
                return UCC_ERR_NO_MEMORY;
            }
            status = oob.allgather(&context->rank, UCC_TEAM_CTX_RANKS(team),
                                   sizeof(ucc_rank_t), oob.coll_info,
                                   &team->oob_req);
            if (UCC_OK != status) {
                ucc_error("failed to start oob allgather for proc info exchange");
                ucc_free(UCC_TEAM_CTX_RANKS(team));
                UCC_TEAM_CTX_RANKS(team) = NULL;
                return status;
            }
        }
        status = oob.req_test(team->oob_req);
        if (status < 0) {
            oob.req_free(team->oob_req);
            ucc_error("oob req test failed during team proc info exchange");
            return status;
        } else if (UCC_INPROGRESS == status) {
            return status;
        }
        oob.req_free(team->oob_req);
        ucc_assert(team->size >= 2);
        UCC_TEAM_CTX_MAP(team) =
            ucc_ep_map_from_array(&UCC_TEAM_CTX_RANKS(team), team->size,
                                  context->addr_storage.size, 1);
    }
    ucc_debug("team %p rank %d, ctx_rank %d, map_type %d", team, team->rank,
              context->rank, UCC_TEAM_CTX_MAP(team).type);
    return UCC_OK;
}

static ucc_status_t ucc_team_build_score_map(ucc_team_t *team)
{
    ucc_coll_score_t *score, *score_merge, *score_next;
    ucc_status_t      status;
    int               i;

    ucc_assert(team->n_cl_teams > 0);
    status = UCC_CL_TEAM_IFACE(team->cl_teams[0])
                 ->team.get_scores(&team->cl_teams[0]->super, &score);
    if (UCC_OK != status) {
        ucc_error("failed to get cl %s scores",
                  UCC_CL_TEAM_IFACE(team->cl_teams[0])->super.name);
        return status;
    }
    for (i = 1; i < team->n_cl_teams; i++) {
        status = UCC_CL_TEAM_IFACE(team->cl_teams[i])
                     ->team.get_scores(&team->cl_teams[i]->super, &score_next);
        if (UCC_OK != status) {
            ucc_error("failed to get cl %s scores",
                      UCC_CL_TEAM_IFACE(team->cl_teams[i])->super.name);
            ucc_coll_score_free(score);
            return status;
        }
        status = ucc_coll_score_merge(score, score_next, &score_merge, 1);
        if (UCC_OK != status) {
            ucc_error("failed to merge scores");
            ucc_coll_score_free(score);
            ucc_coll_score_free(score_next);
            return status;
        }
        score = score_merge;
    }
    status = ucc_coll_score_build_map(score, &team->score_map);
    if (UCC_OK != status) {
        ucc_error("failed to build score map");
    }
    return status;
}

ucc_status_t ucc_team_create_test_single(ucc_context_t *context,
                                         ucc_team_t    *team)
{
    ucc_status_t status = UCC_OK;

    switch (team->state) {
    case UCC_TEAM_ADDR_EXCHANGE:
        status = ucc_team_exchange(context, team);
        if (UCC_OK != status) {
            goto out;
        }
        team->state = UCC_TEAM_SERVICE_TEAM;
        /* fall through */
    case UCC_TEAM_SERVICE_TEAM:
        if ((context->cl_flags & UCC_BASE_LIB_FLAG_SERVICE_TEAM_REQUIRED) ||
            ((context->cl_flags & UCC_BASE_LIB_FLAG_TEAM_ID_REQUIRED) &&
             (team->id == 0))) {
            /* We need service team either when it is explicitly required
             * by any CL/TL (e.g. CL/HIER) or if TEAM_ID is required but
             * not provided by the user
             */
            status = ucc_team_create_service_team(context, team);
            if (UCC_OK != status) {
                goto out;
            }
        }
        team->state = UCC_TEAM_ALLOC_ID;
        /* fall through */
    case UCC_TEAM_ALLOC_ID:
        if (context->cl_flags & UCC_BASE_LIB_FLAG_TEAM_ID_REQUIRED) {
            status = ucc_team_alloc_id(team);
            if (UCC_OK != status) {
                goto out;
            }
        }
        team->bp.id = team->id;
        team->state = UCC_TEAM_CL_CREATE;
        if (team->service_team) {
            /* update service team id */
            UCC_TL_TEAM_IFACE(team->service_team)->scoll.update_id
                (&team->service_team->super, team->id);
        }
        /* fall through */
    case UCC_TEAM_CL_CREATE:
        status = ucc_team_create_cls(context, team);
        break;
    case UCC_TEAM_ACTIVE:
        return UCC_OK;
    }
out:
    if (UCC_OK == status) {
        team->state = UCC_TEAM_ACTIVE;
        status = ucc_team_build_score_map(team);
    }

    if (UCC_OK == status &&
        ucc_global_config.log_component.log_level >= UCC_LOG_LEVEL_INFO &&
        team->rank == 0) {
        ucc_info("===== COLL_SCORE_MAP (team_id %d, size %u) =====",
                 team->id, team->size);
        ucc_coll_score_map_print_info(team->score_map,
                                      ucc_global_config.log_component.log_level);
        ucc_info("================================================");
    }
    /* TODO: add team/coll selection and check if some teams are never
             used after selection and clean them up */
    if (UCC_OK == status && team->cache_pending_insert) {
        ucc_team_cache_admit(team);
    }
    return status;
}

ucc_status_t ucc_team_create_test(ucc_team_h team)
{
    if (NULL == team) {
        ucc_error("ucc_team_create_test: invalid team handle: NULL");
        return UCC_ERR_INVALID_PARAM;
    }
    /* we don't support multiple contexts per team yet */
    ucc_assert(team->num_contexts == 1);
    if (team->state == UCC_TEAM_ACTIVE) {
        return UCC_OK;
    }
    return ucc_team_create_test_single(team->contexts[0], team);
}

/* Polls: returns UCC_INPROGRESS until every component has been destroyed */
ucc_status_t ucc_team_destroy_single(ucc_team_h team, unsigned flags)
{
    int             force = flags & UCC_TEAM_DESTROY_FLAG_FORCE;
    ucc_cl_iface_t *cl_iface;
    int             i;
    ucc_status_t    status;

    if (team->service_team) {
        if (UCC_OK != (status = UCC_TL_CTX_IFACE(team->contexts[0]->service_ctx)
                       ->team.destroy(&team->service_team->super))) {
            if (!force || (status == UCC_INPROGRESS)) {
                return status;
            }
            team->destroy_status = status;
        }
        team->service_team = NULL;
        ucc_tl_context_put(team->contexts[0]->service_ctx);
    }
    for (i = 0; i < team->n_cl_teams; i++) {
        if (!team->cl_teams[i])
            continue;
        cl_iface = UCC_CL_TEAM_IFACE(team->cl_teams[i]);
        if (UCC_OK !=
            (status = cl_iface->team.destroy(&team->cl_teams[i]->super))) {
            if (status == UCC_INPROGRESS) {
                return status;
            }
            if (!force) {
                return status;
            }
            team->destroy_status = status;
        }
        team->cl_teams[i] = NULL;
    }

    /* Safe here: the TL nested maps aliasing ctx_map are destroyed above */
    ucc_team_artifacts_put(team->artifacts);
    team->artifacts = NULL;

    /* Free only an OOB this team owns, whether or not it has a service team */
    if (team->internal_oob) {
        ucc_internal_oob_finalize(&team->bp.params.oob);
        team->internal_oob = 0;
    }

    if ((ucc_global_config.log_component.log_level >= UCC_LOG_LEVEL_INFO) &&
        (team->rank == 0)) {
        ucc_info("team destroyed, team_id %d", team->id);
    }

    if (team->score_map) { /* NULL for a shell that never finished building */
        ucc_coll_score_free_map(team->score_map);
        team->score_map = NULL;
    }
    ucc_free(team->addr_storage.storage);
    status = team->destroy_status;
    if (status == UCC_OK) {
        ucc_team_release_id(team);
    } else {
        /* The id stays taken: a TL team may still match on it */
        ucc_error("team %p teardown failed (%s); team-id %u is not reused "
                  "and the failed component's state is abandoned",
                  (void *)team, ucc_status_string(status), (unsigned)team->id);
    }

    ucc_free(team->cl_teams);
    ucc_free(team->contexts);
    ucc_team_cache_identity_free(&team->cache_identity);
    ucc_free(team);
    /* The team is gone: an error would make a ucc_team_destroy caller retry */
    return force ? status : UCC_OK;
}

ucc_status_t ucc_team_destroy(ucc_team_h team)
{
    ucc_team_cache_t *cache;
    ucc_team_flush_t *flush;
    ucc_status_t      status;
    int               pending = 0;
    uint64_t          hash;

    if (NULL == team) {
        ucc_error("ucc_team_destroy: invalid team handle: NULL");
        return UCC_ERR_INVALID_PARAM;
    }

    if (team->state != UCC_TEAM_ACTIVE) {
        ucc_error("team %p is used before team_create is completed", team);
        return UCC_ERR_INVALID_PARAM;
    }

    /* A dormant team is cache-owned; only a live user may release it */
    if (team->cache_state == UCC_TEAM_CACHE_STATE_DORMANT) {
        ucc_error("team %p is retained by the team cache and has no live "
                  "user; refusing to destroy it",
                  team);
        return UCC_ERR_INVALID_PARAM;
    }

    /* we don't support multiple contexts per team yet */
    ucc_assert(team->num_contexts == 1);

    /* Drain all subgroups while the parent transports are still usable.
     * A cached team must also release its receives before its id is reused. */
    ucc_list_for_each (flush, &team->flush_list, link) {
        status = flush->progress(flush);
        if (status < 0) {
            return status;
        }
        pending |= (status == UCC_INPROGRESS);
    }
    if (pending) {
        ucc_context_progress(team->contexts[0]);
        return UCC_INPROGRESS;
    }

    if (team->cache_state != UCC_TEAM_CACHE_STATE_LIVE) {
        return ucc_team_destroy_single(team, 0);
    }
    cache = team->contexts[0]->team_cache;
    hash  = team->cache_identity.hash;
    ucc_assert(cache != NULL);

    /* Stale persistent handles must not survive into a re-adopted team, nor
       a team that one of its CL/TL teams does not let the cache keep */
    if (team->persistent_coll_count > 0 ||
        !(ucc_team_cache_caps(team) & UCC_TEAM_CACHE_CAP_DORMANT)) {
        ucc_debug("team cache: team %p has %u outstanding persistent handle(s) "
                  "or a TL refused, tearing down instead of caching "
                  "(hash=0x%" PRIx64 ")",
                  (void *)team, team->persistent_coll_count, hash);

        ucc_spin_lock(&cache->lock);
        ucc_team_cache_detach(cache, team);
        ucc_spin_unlock(&cache->lock);
        return ucc_team_destroy_single(team, 0);
    }

    /* A cached team is retained, keeping its id and its CL/TL teams */
    ucc_spin_lock(&cache->lock);
    ucc_team_cache_set_state(cache, team, UCC_TEAM_CACHE_STATE_DORMANT);
    ucc_spin_unlock(&cache->lock);

    /* Once dormant another create may adopt the team, so do not read it */
    ucc_debug("team cache: team %p now dormant, retained for reuse "
              "(hash=0x%" PRIx64 ")", (void *)team, hash);
    return UCC_OK; /* callers spin on UCC_INPROGRESS, so never return it */
}

int ucc_team_id_pool_ffs_clear(uint64_t *value)
{
    int i;
    for (i=0; i<64; i++) {
        if (*value & ((uint64_t)1 << i)) {
            *value &= ~((uint64_t)1 << i);
            return i+1;
        }
    }
    return 0;
}

void ucc_team_id_pool_set_bit(uint64_t *local, int id)
{
    int map_pos;
    int pos;

    ucc_assert(id >= 1);
    map_pos = (id-1) / 64;
    pos     = (id-1) % 64;
    local[map_pos] |= ((uint64_t)1 << pos);
}

static ucc_status_t ucc_team_alloc_id(ucc_team_t *team)
{
    /* at least 1 ctx is always available */
    ucc_context_t   *ctx      = team->contexts[0];
    uint64_t        *local, *global, *snapshot;
    ucc_status_t     status;
    int              pos, i;

    if (team->id > 0) {
        ucc_assert(UCC_TEAM_ID_IS_EXTERNAL(team));
        return UCC_OK;
    }

    if (!ctx->ids.pool) {
        ctx->ids.pool = ucc_malloc(ctx->ids.pool_size*3*sizeof(uint64_t),
                                   "ids_pool");
        if (!ctx->ids.pool) {
            ucc_error("failed to allocate %zd bytes for team_ids_pool",
                      ctx->ids.pool_size*3*sizeof(uint64_t));
            return UCC_ERR_NO_MEMORY;
        }
        /* init all bits to 1 - all available */
        memset(ctx->ids.pool, 255, ctx->ids.pool_size*3*sizeof(uint64_t));
    }
    local    = ctx->ids.pool;
    global   = ctx->ids.pool + ctx->ids.pool_size;
    snapshot = global + ctx->ids.pool_size;

    if (!team->sreq) {
        ucc_subset_t subset = {.map.type   = UCC_EP_MAP_FULL,
                               .map.ep_num = team->size,
                               .myrank     = team->rank};
        /* The allreduce reads sbuf twice, so a release must not change it */
        ucc_spin_lock(&ctx->ids.lock);
        memcpy(snapshot, local, ctx->ids.pool_size * sizeof(uint64_t));
        ucc_spin_unlock(&ctx->ids.lock);
        status = ucc_service_allreduce(team, snapshot, global, UCC_DT_UINT64,
                                       ctx->ids.pool_size,
                                       UCC_OP_BAND, subset,
                                       &team->sreq);
        if (status < 0) {
            return status;
        }
    }
    ucc_context_progress(ctx);
    status = ucc_service_coll_test(team->sreq);
    if (status < 0) {
        ucc_error("service allreduce test failure: %s",
                  ucc_status_string(status));
        return status;
    } else if (status != UCC_OK) {
        return status;
    }
    ucc_service_coll_finalize(team->sreq);
    team->sreq = NULL;
    /* Only the chosen id leaves the local pool: ids freed meanwhile stay */
    pos = 0;
    for (i=0; i<ctx->ids.pool_size; i++) {
        if ((pos = ucc_team_id_pool_ffs_clear(&global[i])) > 0) {
            break;
        }
    }
    if (pos > 0) {
        ucc_assert(pos <= 64);
        team->id = (uint16_t)(i*64+pos);
        ucc_spin_lock(&ctx->ids.lock);
        ucc_assert(local[i] & UCC_BIT(pos - 1));
        local[i] &= ~UCC_BIT(pos - 1);
        ucc_spin_unlock(&ctx->ids.lock);
        ucc_debug("allocated ID %d for team %p", team->id, team);
    } else {
        ucc_warn("could not allocate team id, whole id space is occupied, "
                 "try increasing UCC_TEAM_IDS_POOL_SIZE");
        return UCC_ERR_NO_RESOURCE;
    }
    ucc_assert(team->id > 0);
    return UCC_OK;
}

static void ucc_team_release_id(ucc_team_t *team)
{
    ucc_context_t *ctx = team->contexts[0];
    /* release the id pool bit if it was not provided by user */
    if (0 != team->id && !UCC_TEAM_ID_IS_EXTERNAL(team)) {
        ucc_spin_lock(&ctx->ids.lock);
        ucc_team_id_pool_set_bit(ctx->ids.pool, team->id);
        ucc_spin_unlock(&ctx->ids.lock);
    }
}
