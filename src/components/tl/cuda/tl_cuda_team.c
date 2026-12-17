/**
 * Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#include "tl_cuda.h"
#include "tl_cuda_coll.h"
#include "tl_cuda_topo.h"
#include "tl_cuda_cache.h"
#ifdef HAVE_NVLS
#include "tl_cuda_nvls.h"
#endif
#include "core/ucc_team.h"
#include "coll_score/ucc_coll_score.h"
#include "utils/ucc_math.h"
#include "utils/arch/cpu.h"
#include "utils/arch/cuda_def.h"
#include "utils/ucc_sys.h"
#include <sys/shm.h>

// Returns supported collectives depending on NVLS availability
// and whether the team is single-node or multi-node.
static uint64_t ucc_tl_cuda_get_supported_colls(const ucc_tl_cuda_team_t *team)
{
    const int is_multinode = !ucc_team_map_is_single_node(
        team->super.super.params.team, team->super.super.params.map);
    // Base TL/CUDA collectives that are supported without NVLS
    uint64_t base_tl_cuda_colls =
        (UCC_COLL_TYPE_ALLTOALL | UCC_COLL_TYPE_ALLTOALLV |
         UCC_COLL_TYPE_ALLGATHER | UCC_COLL_TYPE_ALLGATHERV |
         UCC_COLL_TYPE_BCAST | UCC_COLL_TYPE_REDUCE_SCATTER |
         UCC_COLL_TYPE_REDUCE_SCATTERV);

#ifdef HAVE_NVLS
    // ALLREDUCE is served by the NVLS algorithms, so advertise it only when
    // NVLS actually initialized for this team (team->nvls.enabled). The device
    // may support multicast while NVLS init fell back (e.g. peer fd import
    // denied in a restricted container); in that case allreduce must NOT be
    // routed to the NVLS path.
    // For multi-node teams TL/CUDA supports ONLY NVLS ALLREDUCE, so without a
    // working NVLS it advertises nothing.
    if (is_multinode) {
        return team->nvls.enabled ? UCC_COLL_TYPE_ALLREDUCE : 0;
    }
    return team->nvls.enabled ? (base_tl_cuda_colls | UCC_COLL_TYPE_ALLREDUCE)
                              : base_tl_cuda_colls;
#else
    if (is_multinode) {
        // TL/CUDA is not supported for multi-node teams
        return 0;
    }
    return base_tl_cuda_colls;
#endif
}

UCC_CLASS_INIT_FUNC(ucc_tl_cuda_team_t, ucc_base_context_t *tl_context,
                    const ucc_base_team_params_t *params)
{
    ucc_tl_cuda_context_t *ctx =
        ucc_derived_of(tl_context, ucc_tl_cuda_context_t);
    ucc_tl_cuda_lib_t     *lib =
        ucc_derived_of(tl_context->lib, ucc_tl_cuda_lib_t);
    // Number of preallocated resource groups for tasks, including the active set.
    uint32_t      resource_num = lib->cfg.max_concurrent * 2;
    ucc_tl_cuda_shm_barrier_t *bar;
    ucc_status_t status;
    cudaError_t st;
    int shm_id, i, j;
    size_t ctrl_size, alloc_size, scratch_size;
    UCC_CLASS_CALL_SUPER_INIT(ucc_tl_team_t, &ctx->super, params);

    self->oob         = params->params.oob;
    self->oob_req     = NULL;
    self->stream      = NULL;
    self->topo        = NULL;
    self->scratch.loc = NULL;
    self->ids         = NULL;
    shm_id = -1;
    self->sync = (void*)-1;
    /* Defensive init: ensure remote scratch mapping arrays are NULL/zeroed
       even if we return early (e.g., multinode NVLS regime or failures) */
    for (i = 0; i < UCC_TL_CUDA_MAX_PEERS; i++) {
        self->scratch.rem[i] = NULL;
        memset(&self->scratch.rem_info[i], 0, sizeof(self->scratch.rem_info[i]));
    }
#ifdef HAVE_NVLS
    /* Zero the nvls struct so that ucc_tl_cuda_nvls_destroy() is safe even if
       we return early below (before nvls_init()/team_create_test() can zero it
       themselves).  All fields are guard-checked (if handle/ptr) in destroy. */
    memset(&self->nvls, 0, sizeof(self->nvls));
#endif

#ifdef HAVE_NVLS
    self->state = UCC_TL_CUDA_NVLS_STATE_INIT;
    if (!ucc_team_map_is_single_node(params->team, params->map)) {
        tl_debug(tl_context->lib, "nvls multinode team regime");
        self->seq_num = 1;
        return UCC_OK;
    }
#else
    if (!ucc_team_map_is_single_node(params->team, params->map)) {
        tl_debug(tl_context->lib, "multinode team is not supported");
        return UCC_ERR_NOT_SUPPORTED;
    }
#endif

    if (UCC_TL_TEAM_SIZE(self) > UCC_TL_CUDA_MAX_PEERS) {
        tl_debug(tl_context->lib,
                 "team size %u exceeds TL/CUDA max supported peers %d",
                 UCC_TL_TEAM_SIZE(self), UCC_TL_CUDA_MAX_PEERS);
        return UCC_ERR_NOT_SUPPORTED;
    }

    self->ids = ucc_malloc((UCC_TL_TEAM_SIZE(self) + 1) * sizeof(*(self->ids)),
                            "ids");
    if (!self->ids) {
        tl_error(tl_context->lib, "failed to alloc ranks id");
        return UCC_ERR_NO_MEMORY;
    }

    // active set
    scratch_size = resource_num * lib->cfg.scratch_size;
    status       = CUDA_FUNC(cudaMalloc(&self->scratch.loc, scratch_size));
    if (status != UCC_OK) {
        tl_error(
            tl_context->lib,
            "failed to alloc scratch buffer size: %ld bytes for rank: %d",
            scratch_size,
            UCC_TL_TEAM_RANK(self));
        goto free_ids;
    }

    status = ucc_tl_cuda_mem_info_get(self->scratch.loc, scratch_size,
                            &self->ids[UCC_TL_TEAM_SIZE(self)].scratch_info);
    if (status != UCC_OK) {
        tl_error(tl_context->lib, "failed to get scratch memory info");
        goto free_scratch;
    }

    ctrl_size = (sizeof(ucc_tl_cuda_sync_t) + sizeof(ucc_tl_cuda_sync_data_t) *
                (UCC_TL_TEAM_SIZE(self) - 1)) * UCC_TL_TEAM_SIZE(self) *
                lib->cfg.max_concurrent +
                sizeof(ucc_tl_cuda_shm_barrier_t) * lib->cfg.max_concurrent +
                sizeof(ucc_tl_cuda_sync_state_t) * lib->cfg.max_concurrent;
    ctrl_size *= 2; // active sets

    if (UCC_TL_TEAM_RANK(self) == 0) {
        alloc_size = ctrl_size;
        status = ucc_sysv_alloc(&alloc_size, (void**)&self->sync, &shm_id);
        if (status != UCC_OK) {
            tl_error(tl_context->lib, "failed to alloc sysv segment");
            /* proceed and notify other ranks about error */
            shm_id = -1;
            goto ids_exchange;
        }
        memset(self->sync, 0, ctrl_size);
        self->bar = (ucc_tl_cuda_shm_barrier_t *)UCC_TL_CUDA_TEAM_SYNC(
            self, 0, resource_num);
        /* active set */
        for (i = 0; i < resource_num; i++) {
            bar = UCC_TL_CUDA_TEAM_BARRIER(self, i);
            bar->tag = UCC_TL_CUDA_TAG_FREE; // mark as free
            for (j = 0; j < UCC_TL_TEAM_SIZE(self); j++) {
                status = ucc_tl_cuda_shm_barrier_init(UCC_TL_TEAM_SIZE(self),
                                                      j, bar);
                if (status != UCC_OK) {
                    tl_error(tl_context->lib,
                             "failed to initialize shm barrier");
                    ucc_sysv_free(self->sync);
                    shm_id = -1;
                    self->sync = (void*)(-1);
                    /* proceed and notify other ranks about error */
                    goto ids_exchange;
                }
            }
        }
    }
ids_exchange:
    self->ids[UCC_TL_TEAM_SIZE(self)].pci_id = ctx->device_id;
    self->ids[UCC_TL_TEAM_SIZE(self)].shm    = shm_id;
    status = self->oob.allgather(&self->ids[UCC_TL_TEAM_SIZE(self)], self->ids,
                                 sizeof(ucc_tl_cuda_rank_id_t),
                                 self->oob.coll_info, &self->oob_req);
    if (UCC_OK != status) {
        tl_error(tl_context->lib, "failed to start oob allgather");
        goto free_devices;
    }
    tl_debug(tl_context->lib, "posted tl team: %p", self);

    self->seq_num = 1;
    self->seq_num_active_set = 1;
    return UCC_OK;

free_devices:
    if (shm_id != -1) {
        ucc_sysv_free(self->sync);
        self->sync = (void*)(-1);
    }
free_scratch:
    st = cudaFree(self->scratch.loc);
    if (st != cudaSuccess) {
        tl_error(
            tl_context->lib,
            "cudaFree failed: %d (%s)",
            st,
            cudaGetErrorName(st));
    }
free_ids:
    ucc_free(self->ids);
    return status;
}

UCC_CLASS_CLEANUP_FUNC(ucc_tl_cuda_team_t)
{
    ucc_tl_cuda_lib_t *lib = ucc_derived_of(self->super.super.context->lib,
                                            ucc_tl_cuda_lib_t);
    // Number of preallocated resource groups for tasks, including the active set.
    uint32_t  resource_num = lib->cfg.max_concurrent * 2;
    ucc_tl_cuda_sync_t *sync;
    cudaError_t st;
    int i, j;

    tl_debug(self->super.super.context->lib, "finalizing tl team: %p", self);
    if (self->topo) {
        ucc_tl_cuda_team_topo_destroy(self->topo);
    }

#ifdef HAVE_NVLS
    // destroy the nvls context
    ucc_tl_cuda_nvls_destroy(self);
#endif

    if (self->ids) {
        if (self->sync != (void*)-1) {
            for (i = 0; i < resource_num; i++) {
                /* Remote event handles opened by this rank live in MY sync
                 * block (slot MY_RANK), not in peer j's block.  Use the
                 * correct base pointer outside the inner loop. */
                sync = UCC_TL_CUDA_TEAM_SYNC(self, UCC_TL_TEAM_RANK(self), i);
                for (j = 0; j < UCC_TL_TEAM_SIZE(self); j++) {
                    if (j == UCC_TL_TEAM_RANK(self)) {
                        continue;
                    }
                    if (sync->data[j].ipc_event_remote) {
                        st = cudaEventDestroy(sync->data[j].ipc_event_remote);
                        if (st != cudaSuccess) {
                            tl_warn(UCC_TL_TEAM_LIB(self), "cudaEventDestroy "
                                    "failed: %d (%s)", st, cudaGetErrorName(st));
                        }
                    }
                }
                sync = UCC_TL_CUDA_TEAM_SYNC(self, UCC_TL_TEAM_RANK(self), i);
                if (sync->ipc_event_local) {
                    st = cudaEventDestroy(sync->ipc_event_local);
                    if (st != cudaSuccess) {
                        tl_warn(UCC_TL_TEAM_LIB(self), "cudaEventDestroy "
                                "failed: %d (%s)", st, cudaGetErrorName(st));
                    }
                }
            }
            ucc_sysv_free(self->sync);
        }
        ucc_free(self->ids);
    }
    if (self->stream) {
        st = cudaStreamDestroy(self->stream);
        if (st != cudaSuccess) {
            tl_warn(UCC_TL_TEAM_LIB(self), "cudaStreamDestroy failed: %d (%s)",
                    st, cudaGetErrorName(st));
        }
    }
    for (i = 0; i < ucc_min(UCC_TL_TEAM_SIZE(self), UCC_TL_CUDA_MAX_PEERS);
         i++) {
        if (self->scratch.rem[i] && self->scratch.rem_info[i].ptr) {
            ucc_tl_cuda_unmap_memhandle((uintptr_t)self->scratch.rem_info[i].ptr,
                                        self->scratch.rem[i],
                                        ucc_tl_cuda_get_cache(self, i), 1);
        }
    }

    if (self->scratch.loc) {
        cudaFree(self->scratch.loc);
    }
}

UCC_CLASS_DEFINE_DELETE_FUNC(ucc_tl_cuda_team_t, ucc_base_team_t);

UCC_CLASS_DEFINE(ucc_tl_cuda_team_t, ucc_tl_team_t);

ucc_status_t ucc_tl_cuda_team_destroy(ucc_base_team_t *tl_team)
{
    UCC_CLASS_DELETE_FUNC_NAME(ucc_tl_cuda_team_t)(tl_team);
    return UCC_OK;
}

ucc_status_t ucc_tl_cuda_team_create_test(ucc_base_team_t *tl_team)
{
    ucc_tl_cuda_team_t *team = ucc_derived_of(tl_team, ucc_tl_cuda_team_t);
    ucc_tl_cuda_lib_t  *lib  = ucc_derived_of(tl_team->context->lib,
                                              ucc_tl_cuda_lib_t);
    // Number of preallocated resource groups for tasks, including the active set.
    uint32_t    resource_num = lib->cfg.max_concurrent * 2;
    ucc_status_t status;
    ucc_tl_cuda_sync_t *sync;
    ucc_tl_cuda_shm_barrier_t *bar;
    volatile ucc_tl_cuda_sync_t *peer_sync;
    int i, j, shm_id;

#ifdef HAVE_NVLS
    if (team->state != UCC_TL_CUDA_NVLS_STATE_INIT) {
        // in that case nvls initialization is in progress
        goto nvls_init;
    }
    if (!ucc_team_map_is_single_node(team->super.super.params.team,
                                     team->super.super.params.map)) {
        // for multinode team skip tl/cuda initialization since it is not supported
        goto nvls_init;
    }
#endif

    if (team->oob_req == NULL) {
        return UCC_OK;
    } else if (team->oob_req == (void*)0x1) {
        goto barrier;
    }
    status = team->oob.req_test(team->oob_req);
    if (status == UCC_INPROGRESS) {
        return UCC_INPROGRESS;
    } else if (status < 0) {
        tl_error(tl_team->context->lib, "oob allgather failed");
        goto exit_err;
    }
    team->oob.req_free(team->oob_req);
    team->oob_req = (void*)0x1;

    for (i = 0; i < UCC_TL_TEAM_SIZE(team); i++) {
        team->scratch.rem[i] = NULL;
    }

    if (!ucc_topo_has_device_info(UCC_TEAM_TOPO(UCC_TL_CORE_TEAM(team)))) {
        tl_debug(tl_team->context->lib,
                 "not all ranks have visible GPU device info; "
                 "skipping TL/CUDA team creation");
        status = UCC_ERR_NOT_SUPPORTED;
        goto exit_err;
    }

    status = ucc_tl_cuda_team_topo_create(&team->super, &team->topo);
    if (status != UCC_OK) {
        goto exit_err;
    }

    for (i = 0; i < UCC_TL_TEAM_SIZE(team); i++) {
        if (i == UCC_TL_TEAM_RANK(team) ||
            !ucc_tl_cuda_team_topo_is_direct(&team->super, team->topo, i,
                                             UCC_TL_TEAM_RANK(team))) {
            team->scratch.rem[i] = NULL;
            continue;
        }
        status = ucc_tl_cuda_map_memhandle(team->ids[i].scratch_info.ptr,
                                           team->ids[i].scratch_info.length,
                                           team->ids[i].scratch_info.handle,
                                           &team->scratch.rem[i],
                                           ucc_tl_cuda_get_cache(team, i));
        if (status != UCC_OK) {
            tl_error(tl_team->context->lib, "failed to map memhandle");
            goto exit_err;
        }
        memcpy(&team->scratch.rem_info[i], &team->ids[i].scratch_info,
               sizeof(ucc_tl_cuda_mem_info_t));
    }

    if (UCC_TL_TEAM_LIB(team)->log_component.log_level >= UCC_LOG_LEVEL_DEBUG) {
        ucc_tl_cuda_team_topo_print_proxies(&team->super, team->topo);
        ucc_tl_cuda_team_topo_print_rings(&team->super, team->topo);
    }

    shm_id = team->ids[0].shm;
    if (shm_id < 0) {
        tl_error(tl_team->context->lib, "failed to create shmem region");
        status = UCC_ERR_NO_MEMORY;
        goto exit_err;
    }
    if (UCC_TL_TEAM_RANK(team) != 0) {
        team->sync = shmat(shm_id, NULL, 0);
        if (team->sync == (void *)-1) {
            tl_error(tl_team->context->lib, "failed to shmat errno: %d (%s)",
                     errno, strerror(errno));
            status = UCC_ERR_NO_MEMORY;
            goto exit_err;
        }
        team->bar = (ucc_tl_cuda_shm_barrier_t*)UCC_TL_CUDA_TEAM_SYNC(team, 0,
                                                       resource_num);
    }
    team->sync_state = (ucc_tl_cuda_sync_state_t*)PTR_OFFSET(team->bar,
                            sizeof(ucc_tl_cuda_shm_barrier_t) *
                            resource_num);

    CUDA_CHECK_GOTO(cudaStreamCreateWithFlags(&team->stream,
        cudaStreamNonBlocking), exit_err, status);

    for (i = 0; i < resource_num; i++) {
        sync = UCC_TL_CUDA_TEAM_SYNC(team, UCC_TL_TEAM_RANK(team), i);
        CUDA_CHECK_GOTO(cudaEventCreateWithFlags(&sync->ipc_event_local,
                                                cudaEventDisableTiming |
                                                cudaEventInterprocess),
                        exit_err, status);
        CUDA_CHECK_GOTO(cudaIpcGetEventHandle(&sync->ev_handle,
                                             sync->ipc_event_local),
                        exit_err, status);
    }

    ucc_memory_cpu_store_fence();
    bar = UCC_TL_CUDA_TEAM_BARRIER(team, 0);
    status = ucc_tl_cuda_shm_barrier_start(UCC_TL_TEAM_RANK(team), bar);
    if (status != UCC_OK) {
        tl_error(tl_team->context->lib, "failed to start shm barrier");
        goto exit_err;
    }

barrier:
    bar = UCC_TL_CUDA_TEAM_BARRIER(team, 0);
    status = ucc_tl_cuda_shm_barrier_test(UCC_TL_TEAM_RANK(team), bar);
    if (status == UCC_INPROGRESS) {
        return status;
    } else if (status != UCC_OK) {
        goto exit_err;
    }

    for (i = 0; i < resource_num; i++) {
        sync = UCC_TL_CUDA_TEAM_SYNC(team, UCC_TL_TEAM_RANK(team), i);
        for (j = 0 ; j < UCC_TL_TEAM_SIZE(team); j++) {
            if (j == UCC_TL_TEAM_RANK(team)) {
                continue;
            }
            peer_sync = UCC_TL_CUDA_TEAM_SYNC(team, j, i);
            CUDA_CHECK_GOTO(cudaIpcOpenEventHandle(&sync->data[j].ipc_event_remote,
                                                  peer_sync->ev_handle),
                           exit_err, status);
        }
    }
    team->oob_req = NULL;
    tl_debug(lib, "initialized tl team: %p", team);

#ifdef HAVE_NVLS
nvls_init:
    if (team->state == UCC_TL_CUDA_NVLS_STATE_INIT) {
        // zero out the nvls struct
        memset(&team->nvls, 0, sizeof(team->nvls));
    }
    // initialize the nvls struct
    status = ucc_tl_cuda_nvls_init(team, tl_team->context);
    switch (status) {
    case UCC_ERR_NOT_SUPPORTED:
        tl_debug(lib, "NVLS is not supported");
        if (!ucc_team_map_is_single_node(team->super.super.params.team,
                                         team->super.super.params.map)) {
            tl_debug(lib, "NVLS is not supported for multi-node team");
            return UCC_ERR_NOT_SUPPORTED;
        }
        break;
    case UCC_INPROGRESS:
        return status;
    case UCC_OK:
        break;
    default:
        /* NVLS init failure is a supported fallback condition (the team is
         * marked NOT_SUPPORTED below so the CL retries another TL). Log at
         * debug level to avoid emitting an error when a fallback exists,
         * mirroring how TL/SHARP reports failed SHARP initialization. */
        tl_debug(
            lib,
            "failed to initialize NVLS with status (%d) %s; "
            "falling back to another transport",
            status,
            ucc_status_string(status));
        // For multi-node teams in NVLS-only mode, no IPC resources were allocated
        // so just return NOT_SUPPORTED to allow fallback to other TLs
        if (!ucc_team_map_is_single_node(team->super.super.params.team,
                                         team->super.super.params.map)) {
            return UCC_ERR_NOT_SUPPORTED;
        }
        // For single-node teams, NVLS failure means cleanup is needed
        // overwrite status since NVLS related calls might have failed
        // and we need to set tl/cuda to not supported
        status = UCC_ERR_NOT_SUPPORTED;
        goto exit_err;
    }
#endif

    return UCC_OK;

exit_err:
    // Clean up CUDA stream if created
    if (team->stream) {
        cudaError_t st = cudaStreamDestroy(team->stream);
        if (st != cudaSuccess) {
            tl_warn(
                lib,
                "cudaStreamDestroy failed during "
                "cleanup: %d (%s)",
                st,
                cudaGetErrorName(st));
        }
        team->stream = NULL;
    }

    // Clean up partially created IPC events (local events)
    // Only access sync structures if shared memory was successfully attached
    if (team->sync != (void *)-1 && team->sync != NULL) {
        for (i = 0; i < resource_num; i++) {
            sync = UCC_TL_CUDA_TEAM_SYNC(team, UCC_TL_TEAM_RANK(team), i);
            if (sync->ipc_event_local) {
                cudaError_t st = cudaEventDestroy(sync->ipc_event_local);
                if (st != cudaSuccess) {
                    tl_warn(
                        lib,
                        "cudaEventDestroy failed during "
                        "cleanup: %d (%s)",
                        st,
                        cudaGetErrorName(st));
                }
                sync->ipc_event_local = NULL;
            }
            // Clean up opened remote event handles
            for (j = 0; j < UCC_TL_TEAM_SIZE(team); j++) {
                if (j == UCC_TL_TEAM_RANK(team)) {
                    continue;
                }
                if (sync->data[j].ipc_event_remote) {
                    cudaError_t st = cudaEventDestroy(
                        sync->data[j].ipc_event_remote);
                    if (st != cudaSuccess) {
                        tl_warn(
                            lib,
                            "cudaEventDestroy failed "
                            "during cleanup: %d (%s)",
                            st,
                            cudaGetErrorName(st));
                    }
                    sync->data[j].ipc_event_remote = NULL;
                }
            }
        }
    }

    // Clean up mapped scratch memory
    for (i = 0; i < ucc_min(UCC_TL_TEAM_SIZE(team), UCC_TL_CUDA_MAX_PEERS);
         i++) {
        if (team->scratch.rem[i] && team->scratch.rem_info[i].ptr) {
            ucc_tl_cuda_unmap_memhandle(
                (uintptr_t)team->scratch.rem_info[i].ptr,
                team->scratch.rem[i],
                ucc_tl_cuda_get_cache(team, i),
                1);
            team->scratch.rem[i] = NULL;
        }
    }

    // Clean up shared memory if attached by non-root
    if (UCC_TL_TEAM_RANK(team) != 0 && team->sync != (void*)-1) {
        if (shmdt(team->sync) != 0) {
            tl_warn(lib, "shmdt failed during cleanup: %s",
                    strerror(errno));
        }
        team->sync = (void*)-1;
    }

    // Reset oob_req state to prevent re-entry into partially initialized code
    // If we set oob_req to (void*)0x1 but then hit an error, we must reset it
    // so that subsequent calls to this function will return the error immediately
    // rather than attempting to continue from the barrier checkpoint
    if (team->oob_req == (void *)0x1) {
        team->oob_req = NULL;
    }

    return status;
}

//NOLINTNEXTLINE tl_team is not used
ucc_status_t ucc_tl_cuda_team_get_attr(const ucc_base_team_t *tl_team,
                                       ucc_base_team_attr_t  *attr)
{
    attr->cache_caps = UCC_TEAM_CACHE_CAP_DORMANT;
    return UCC_OK;
}

ucc_status_t ucc_tl_cuda_team_get_scores(ucc_base_team_t *tl_team,
                                         ucc_coll_score_t **score_p)
{
    ucc_tl_cuda_team_t *team = ucc_derived_of(tl_team, ucc_tl_cuda_team_t);
    ucc_base_context_t *ctx  = UCC_TL_TEAM_CTX(team);
    ucc_memory_type_t   mt   = UCC_MEMORY_TYPE_CUDA;
    ucc_coll_score_t   *score;
    ucc_status_t        status;
    int                 i;
    ucc_coll_score_team_info_t team_info;

    team_info.alg_fn              = ucc_tl_cuda_alg_id_to_init;
    team_info.default_score       = UCC_TL_CUDA_DEFAULT_SCORE;
    team_info.init                = ucc_tl_cuda_coll_init;
    team_info.num_mem_types       = 1;
    team_info.supported_mem_types = &mt;
    team_info.supported_colls     = ucc_tl_cuda_get_supported_colls(team);
    team_info.size                = UCC_TL_TEAM_SIZE(team);

    status =
        ucc_coll_score_build_default(tl_team, UCC_TL_CUDA_DEFAULT_SCORE,
                                     ucc_tl_cuda_coll_init,
                                     team_info.supported_colls,
                                     &mt, 1, &score);
    if (UCC_OK != status) {
        return status;
    }

    for (i = 0; i < UCC_TL_CUDA_N_DEFAULT_ALG_SELECT_STR; i++) {
        status = ucc_coll_score_update_from_str(
            ucc_tl_cuda_default_alg_select_str[i], &team_info,
            &team->super.super, score);
        if (UCC_OK != status) {
            tl_error(tl_team->context->lib,
                     "failed to apply default coll select setting: %s",
                     ucc_tl_cuda_default_alg_select_str[i]);
            goto err;
        }
    }

    if (strlen(ctx->score_str) > 0) {
        status = ucc_coll_score_update_from_str(ctx->score_str, &team_info,
                                                &team->super.super, score);
        if ((status < 0) && (status != UCC_ERR_INVALID_PARAM) &&
            (status != UCC_ERR_NOT_SUPPORTED)) {
            goto err;
        }
    }

    *score_p = score;
    return UCC_OK;
err:
    ucc_coll_score_free(score);
    return status;
}
