/**
 * Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#ifndef UCC_CONTEXT_H_
#define UCC_CONTEXT_H_

#include "ucc/api/ucc.h"
#include "ucc_progress_queue.h"
#include "utils/ucc_list.h"
#include "utils/ucc_spinlock.h"
#include "utils/ucc_proc_info.h"
#include "components/topo/ucc_topo.h"

/* Forward declaration, so context callers need not see the cache */
typedef struct ucc_team_cache ucc_team_cache_t;

#define UCC_MEM_MAP_TL_NAME_LEN 8

typedef struct ucc_lib_info          ucc_lib_info_t;
typedef struct ucc_cl_context        ucc_cl_context_t;
typedef struct ucc_tl_context        ucc_tl_context_t;
typedef struct ucc_cl_context_config ucc_cl_context_config_t;
typedef struct ucc_tl_context_config ucc_tl_context_config_t;
typedef struct ucc_tl_team           ucc_tl_team_t;

typedef unsigned (*ucc_context_progress_fn_t)(void *progress_arg);

typedef struct ucc_team_id_pool {
    uint64_t      *pool;
    uint32_t       pool_size;
    ucc_spinlock_t lock; /* guards local word updates and the snapshot copy */
} ucc_team_id_pool_t;

typedef struct ucc_context_id {
    ucc_proc_info_t pi;
    uint32_t        seq_num;
} ucc_context_id_t;

#define UCC_CTX_ID_EQUAL(_id1, _id2) (UCC_PROC_INFO_EQUAL((_id1).pi, (_id2).pi) \
                                      && (_id1).seq_num == (_id2).seq_num)

enum {
    /* all ranks have identical set of TLs*/
    UCC_ADDR_STORAGE_FLAG_TLS_SYMMETRIC = UCC_BIT(0),
    /* addr_storage holds ctx_id+host_info prefix rows (ucc_core_ctx_id_exchange);
       use ucc_core_addr_exchange_after_ctx_id instead of ucc_core_addr_exchange */
    UCC_ADDR_STORAGE_FLAG_CTX_ID_PREFIX = UCC_BIT(1),
};

typedef struct ucc_addr_storage {
    void      *storage;
    void      *oob_req;
    size_t     addr_len;
    ucc_rank_t size;
    ucc_rank_t rank;
    uint64_t   flags;
} ucc_addr_storage_t;

typedef struct ucc_context {
    ucc_lib_info_t          *lib;
    ucc_context_params_t     params;
    ucc_context_attr_t       attr;
    ucc_thread_mode_t        thread_mode;
    ucc_cl_context_t       **cl_ctx;
    ucc_tl_context_t       **tl_ctx;
    ucc_tl_context_t        *service_ctx;
    unsigned                 n_cl_ctx;
    unsigned                 n_tl_ctx;
/**
 *  number of TL/CL components whose addresses are packed into
 *  ucc_context->attr.addr
 */
    int                      n_addr_packed;
    ucc_config_names_array_t all_tls;
    ucc_config_names_array_t net_devices;
    ucc_list_link_t          progress_list;
    ucc_progress_queue_t    *pq;
    ucc_team_id_pool_t       ids;
    ucc_context_id_t         id;
    ucc_addr_storage_t       addr_storage;
/**
 *  rank of a process in the "global" (with OOB) context
 */
    ucc_rank_t               rank;
    ucc_context_topo_t      *topo;
    uint64_t                 cl_flags;
    ucc_tl_team_t           *service_team;
    int                      service_tl_failed; /* TL/UCP ctx create failed */
    int32_t                  throttle_progress;
    ucc_team_cache_t        *team_cache;
} ucc_context_t;

typedef struct ucc_context_config {
    ucc_lib_info_t           *lib;
    ucc_cl_context_config_t **cl_cfgs;
    ucc_tl_context_config_t **tl_cfgs;
    int                       n_cl_cfg;
    int                       n_tl_cfg;
    uint32_t                  team_ids_pool_size;
    uint32_t                  team_cache_enable;
    uint32_t                  team_cache_max_size;
    uint32_t                  team_cache_eviction;
    uint32_t                  team_cache_disable_linear_check;
    uint32_t                  team_cache_dump_stats;
    uint32_t                  team_cache_derived;
    uint32_t                  team_cache_reseat;
    uint32_t                  team_cache_agreement;
    uint32_t                  estimated_num_eps;
    uint32_t                  estimated_num_ppn;
    uint32_t                  lock_free_progress_q;
    uint32_t                  internal_oob;
    uint32_t                  throttle_progress;
    ucs_config_names_array_t  net_devices;
    unsigned long             node_local_id;
} ucc_context_config_t;

typedef struct ucc_mem_map_tl_t {
    size_t packed_size;
    char   tl_name[UCC_MEM_MAP_TL_NAME_LEN];
    void  *tl_data; /* tl specific data */
} ucc_mem_map_tl_t;

typedef struct ucc_mem_map_memh_t {
    ucc_mem_map_mode_t mode;
    ucc_context_h      context;
    void              *address;
    size_t             len;
    ucc_mem_map_tl_t  *tl_h;
    int                num_tls;
    char               pack_buffer[0];
} ucc_mem_map_memh_t;

/* Internal function for context creation that takes explicit
   pointer for proc_info */
ucc_status_t ucc_context_create_proc_info(ucc_lib_h                   lib,
                                          const ucc_context_params_t *params,
                                          const ucc_context_config_h  config,
                                          ucc_context_h              *context,
                                          ucc_proc_info_t            *proc_info);

/* Any internal UCC component (TL, CL, etc) may register its own
   progress callback fn (and argument for the callback) into core
   ucc context. Those callbacks will be triggered as part of
   ucc_context_progress.
   Any progress callback fn inserted is required to be thread safe.
   If not, we need to add to this engine a thread safe mechanism. */

ucc_status_t ucc_context_progress_register(ucc_context_t *ctx,
                                           ucc_context_progress_fn_t fn,
                                           void *progress_arg);

ucc_status_t ucc_context_progress_deregister(ucc_context_t *ctx,
                                             ucc_context_progress_fn_t fn,
                                             void *progress_arg);
/* Performs address exchange between the processes group defined by OOB.
   This function can be used either at context creation time
   (if ctx is global) or at team creation time.
   The function is non-blocking and can return UCC_INPROGRESS.
   If caller needs a blocking behavior then the function
   must be called until UCC_OK is returned.

   The addresses are stored in the addr_storage data structure.

   The addressing data of rank "i" (according to OOB) can be accessed
   with UCC_ADDR_STORAGE_RANK_HEADER macro defined below.
*/
ucc_status_t ucc_core_addr_exchange(ucc_context_t *context, ucc_oob_coll_t *oob,
                                    ucc_addr_storage_t *addr_storage);

/* Same outcome as ucc_core_addr_exchange, but skips re-gathering the ctx_id+host
   prefix when addr_storage already holds that layout from ucc_core_ctx_id_exchange
   (UCC_ADDR_STORAGE_FLAG_CTX_ID_PREFIX, stride addr_len == prefix size). */
ucc_status_t ucc_core_addr_exchange_after_ctx_id(
    ucc_context_t *context, ucc_oob_coll_t *oob, ucc_addr_storage_t *addr_storage);

/* Performs context id address exchange between the processes group defined by OOB.
   This function is used to exchange the context ids between the processes in order
   to find the local rank.
*/
ucc_status_t ucc_core_ctx_id_exchange(ucc_context_t *context, ucc_oob_coll_t *oob,
                                      ucc_addr_storage_t *addr_storage);

/* UCC context packed address layout:
   --------------------------------------------------------------------------
   |ctx_id|host_info|n_components|id0|offset0|id1|offset1|..|
   |idN|offsetN|data0|data1|..|dataN|
   --------------------------------------------------------------------------
   each component can extract its own addressing using offset into data.
   Offset is found by id. */
typedef struct ucc_context_addr_header {
    ucc_context_id_t ctx_id;
    ucc_host_info_t  host_info;
    int n_components; // Number of CL/TL components whose address is packed
    struct {
        unsigned long id;     // id of component computed during framework load
        ptrdiff_t     offset; // offset of the address of the component in the
            // packed data array. Component from the start of the header
    } components[1];
} ucc_context_addr_header_t;

#define UCC_CONTEXT_ADDR_HEADER_SIZE(_n_components)                            \
    ({                                                                         \
        ucc_context_addr_header_t _h;                                          \
        size_t                    _size;                                       \
        _size = sizeof(_h) + sizeof(_h.components[0]) * (_n_components - 1);   \
        _size;                                                                 \
    })

#define UCC_CONTEXT_ADDR_DATA(_header)                                         \
    PTR_OFFSET(_header, UCC_CONTEXT_ADDR_HEADER_SIZE(_header->n_components))

#define UCC_ADDR_STORAGE_RANK_HEADER(_storage, _rank)                          \
    (ucc_context_addr_header_t *)PTR_OFFSET((_storage)->storage,               \
                                            (_storage)->addr_len *(_rank))
#endif
