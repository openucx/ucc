/**
 * Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#ifndef UCC_TEAM_H_
#define UCC_TEAM_H_

#include "ucc/api/ucc.h"
#include "utils/ucc_datastruct.h"
#include "utils/ucc_coll_utils.h"
#include "utils/ucc_list.h"
#include "ucc_context.h"
#include "ucc_team_cache.h"
#include "utils/ucc_math.h"
#include "components/base/ucc_base_iface.h"
#include "components/cl/ucc_cl.h"
#include "components/tl/ucc_tl.h"
#include "coll_score/ucc_coll_score.h"

typedef struct ucc_service_coll_req ucc_service_coll_req_t;

typedef enum {
    UCC_TEAM_ADDR_EXCHANGE,
    UCC_TEAM_SERVICE_TEAM,
    UCC_TEAM_ALLOC_ID,
    UCC_TEAM_CL_CREATE,
    UCC_TEAM_ACTIVE,
    UCC_TEAM_CACHE_AGREE,         /* cache-action vote in flight */
    UCC_TEAM_CACHE_MISS_TEARDOWN, /* vote lost, draining before a rebuild */
    /* Terminal, vote failed: the handle is uncached and destroy frees it */
    UCC_TEAM_CREATE_FAILED,
} ucc_team_state_t;

/* Refcounted holder of the per-team state that derived teams may share */
typedef struct ucc_team_artifacts {
    ucc_ep_map_t   ctx_map;   /*< map to the ctx ranks, set if CTX is global */
    ucc_rank_t    *ctx_ranks; /*< UCC-owned backing array of ctx_map, or NULL */
    ucc_topo_t    *topo;      /*< subset topology */
    int            refcount;  /*< number of teams pointing at this holder */
    ucc_spinlock_t lock;      /*< guards refcount */
} ucc_team_artifacts_t;

/* Allocate a holder, refcount 1, artifacts zeroed */
ucc_team_artifacts_t *ucc_team_artifacts_alloc(void);

/* Add a reference and return @a, for call site convenience */
ucc_team_artifacts_t *ucc_team_artifacts_get(ucc_team_artifacts_t *a);

/* Drop a reference; at zero release the contents and the holder */
void ucc_team_artifacts_put(ucc_team_artifacts_t *a);

#define UCC_TEAM_CTX_MAP(_team)   ((_team)->artifacts->ctx_map)
#define UCC_TEAM_CTX_RANKS(_team) ((_team)->artifacts->ctx_ranks)
#define UCC_TEAM_TOPO(_team)      ((_team)->artifacts->topo)

typedef struct ucc_team {
    ucc_team_state_t        state;
    ucc_context_t **        contexts;
    uint32_t                num_contexts;
    ucc_base_team_params_t  bp;
    ucc_team_oob_coll_t     runtime_oob;
    ucc_cl_team_t **        cl_teams;
    int                     n_cl_teams;
    int                     last_team_create_posted;
    uint16_t                id; /*< context-uniq team identifier */
    ucc_rank_t              rank;
    ucc_rank_t              size;
    ucc_tl_team_t *         service_team;
    ucc_service_coll_req_t *sreq;
    ucc_addr_storage_t      addr_storage; /*< addresses of team endpoints */
    void *                  oob_req;
    ucc_team_artifacts_t   *artifacts; /*< ctx_map/ctx_ranks/topo holder */
    ucc_score_map_t        *score_map; /*< score map of CLs */
    uint32_t                seq_num;
    ucc_team_cache_identity_t cache_identity;
    ucc_list_link_t           cache_link;  /* live, dormant or reserved list */
    ucc_list_link_t           bucket_link; /* same-hash chain off the bucket */
    ucc_team_cache_state_t    cache_state;
    int                       cache_pending_insert; /* cacheable, not yet in */
    int                       is_derived; /* borrows a parent's artifacts */
    ucc_team_cache_vote_t    *cache_vote; /* set while a vote is in flight */
    uint64_t                  cache_parent_instance_cookie;
    uint32_t                  persistent_coll_count; /* handles, atomic */
    uint8_t                   internal_oob; /* bp.params.oob is UCC-owned */
    ucc_status_t              destroy_status; /* forced-teardown error */
    uint8_t                   reseat_ok; /* all CL/TL teams can re-seat */
} ucc_team_t;

/* If the bit is set then team_id is provided by the user */
#define UCC_TEAM_ID_EXTERNAL_BIT ((uint16_t)UCC_BIT(15))
#define UCC_TEAM_ID_IS_EXTERNAL(_team) (team->id & UCC_TEAM_ID_EXTERNAL_BIT)
#define UCC_TEAM_ID_MAX ((uint16_t)UCC_BIT(15) - 1)

void ucc_copy_team_params(ucc_team_params_t *dst, const ucc_team_params_t *src);

/* Team-id pool bit helpers; bit (pos - 1) of word i encodes id i * 64 + pos */
int  ucc_team_id_pool_ffs_clear(uint64_t *value);
void ucc_team_id_pool_set_bit(uint64_t *local, int id);

/* Non-zero if @parent is ACTIVE with materialized artifacts to lend */
int ucc_team_can_derive_from(const ucc_team_t *parent);

/* Move @team and every CL/TL team it owns to the tag domain of @new_ext_id */
void ucc_team_reseat_id(ucc_team_t *team, uint16_t new_ext_id);

/* Attach @team to @held_artifacts, consuming that reference */
void ucc_team_init_derived(
    ucc_team_t *team, ucc_team_artifacts_t *held_artifacts);

enum {
    /* Keep what ucc_team_reset_for_rebuild reuses */
    UCC_TEAM_DESTROY_FLAG_REBUILD = UCC_BIT(0),
    /* Go on past a failed component, return its status once all is freed */
    UCC_TEAM_DESTROY_FLAG_FORCE   = UCC_BIT(1)
};

/* Polls: returns UCC_INPROGRESS until every component has been destroyed */
ucc_status_t ucc_team_destroy_single(ucc_team_h team, unsigned flags);

/* What every CL team of @team, and its service team, lets the cache do */
unsigned ucc_team_cache_caps(ucc_team_t *team);

/* Returns addressing information for "rank" in a team.
   If ucc context was created with OOB then addr storage is located on context.
   In that case we need to map rank to ctx_rank first. Otherwise, addr
   storage is per-team: just use rank then.

   The returned value is "header": it stores proc_info, host info, ctx_id and
   addresses of TL/CL components.*/
static inline ucc_context_addr_header_t *
ucc_get_team_ep_header(ucc_context_t *context, ucc_team_t *team,
                       ucc_rank_t rank)
{
    ucc_addr_storage_t *storage      = context->addr_storage.storage
                                           ? &context->addr_storage
                                           : &team->addr_storage;
    ucc_rank_t          storage_rank =
        context->addr_storage.storage
                     ? (team ? ucc_ep_map_eval(UCC_TEAM_CTX_MAP(team), rank)
                             : rank)
                     : rank;

    return UCC_ADDR_STORAGE_RANK_HEADER(storage, storage_rank);
}

/* Gets the component specific address of rank in a team.
   First we get the header, and then find the component address
   by offset.
   Returns NULL if the requested component is not present in the peer's
   packed address. */
static inline void *ucc_get_team_ep_addr(ucc_context_t *context,
                                         ucc_team_t *team, ucc_rank_t rank,
                                         unsigned long component_id)
{
    ucc_context_addr_header_t *h    = ucc_get_team_ep_header(context, team,
                                                             rank);
    void                      *addr = NULL;
    int                        i;
    for (i = 0; i < h->n_components; i++) {
        if (h->components[i].id == component_id) {
            addr = PTR_OFFSET(h, h->components[i].offset);
            break;
        }
    }
    return addr;
}

static inline ucc_rank_t ucc_get_ctx_rank(ucc_team_t *team, ucc_rank_t team_rank)
{
    return ucc_ep_map_eval(UCC_TEAM_CTX_MAP(team), team_rank);
}

static inline ucc_host_id_t ucc_team_rank_host_id(ucc_rank_t rank, ucc_team_t *team)
{
    ucc_topo_t *topo = UCC_TEAM_TOPO(team);

    return topo->topo->procs[ucc_get_ctx_rank(team, rank)].host_id;
}

static inline int ucc_team_ranks_on_same_node(ucc_rank_t rank1, ucc_rank_t rank2,
                                              ucc_team_t *team)
{
    ucc_context_addr_header_t *h1 = ucc_get_team_ep_header(team->contexts[0],
                                                           team, rank1);
    ucc_context_addr_header_t *h2 = ucc_get_team_ep_header(team->contexts[0],
                                                           team, rank2);

    return h1->ctx_id.pi.host_hash == h2->ctx_id.pi.host_hash;
}

static inline int ucc_team_map_is_single_node(ucc_team_t *team,
                                              ucc_ep_map_t map)
{
    uint64_t   i;
    ucc_rank_t r, r0;

    r0 = ucc_ep_map_eval(map, 0);
    for (i = 1; i < map.ep_num; i++) {
        r = ucc_ep_map_eval(map, i);
        if (!ucc_team_ranks_on_same_node(r0, r, team)) {
            return 0;
        }
    }
    return 1;
}

#endif
