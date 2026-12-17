/**
 * Copyright (c) 2023-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#include "ucc_tl_mlx5_mcast_p2p.h"
#include "utils/ucc_coll_utils.h"

static inline void ucc_tl_mlx5_mcast_p2p_completion_cb(void* context)
{
    ucc_tl_mlx5_mcast_p2p_completion_obj_t *obj =
        (ucc_tl_mlx5_mcast_p2p_completion_obj_t *)context;
    ucc_coll_req_h req;

    ucc_assert(obj != NULL && obj->compl_cb != NULL);
    ucc_assert(obj->req != NULL);

    /* The callback can return obj to the completion pool. */
    req = obj->req;
    obj->compl_cb(obj);
    ucc_collective_finalize(req);
}

void ucc_tl_mlx5_mcast_completion_cb(void* context, ucc_status_t status) //NOLINT
{
    ucc_tl_mlx5_mcast_p2p_completion_cb(context);
}

static inline ucc_status_t ucc_tl_mlx5_mcast_do_p2p_bcast_nb(
    void *buf, size_t len, ucc_rank_t peer, ucc_memory_type_t mem_type,
    ucc_tl_mlx5_mcast_oob_p2p_context_t    *ctx,
    ucc_tl_mlx5_mcast_p2p_completion_obj_t *obj, int is_send)
{
    ucc_coll_args_t args = {0};
    ucc_rank_t      rank = ctx->base_team->rank;
    ucc_status_t    status;

    peer = ucc_ep_map_eval(ctx->subset.map, peer);
    tl_trace(
        ctx->lib,
        "P2P: %s peer %d Msg Size %ld",
        is_send ? "SEND" : "RECV",
        peer,
        len);
    args.mask              = UCC_COLL_ARGS_FIELD_ACTIVE_SET |
                             UCC_COLL_ARGS_FIELD_CB;
    args.coll_type         = UCC_COLL_TYPE_BCAST;
    args.src.info.buffer   = buf;
    args.src.info.count    = len;
    args.src.info.datatype = UCC_DT_INT8;
    args.src.info.mem_type = mem_type;
    args.root              = is_send ? rank : peer;
    args.cb.cb             = ucc_tl_mlx5_mcast_completion_cb;
    args.cb.data           = obj;
    args.active_set.size   = 2;
    args.active_set.start  = args.root;
    args.active_set.stride = is_send ? (int64_t)peer - rank
                                     : (int64_t)rank - peer;
    args.tag               = ctx->p2p_tag;

    status                 = ucc_collective_init_internal(
        &args, &obj->req, ctx->base_team, UCC_BASE_CARGS_INTERNAL_TAG);
    if (ucc_unlikely(status != UCC_OK)) {
        tl_error(ctx->lib, "nonblocking p2p init failed");
        return status;
    }

    return ucc_collective_post(obj->req);
}

ucc_status_t ucc_tl_mlx5_mcast_p2p_send_nb(
    void *src, size_t size, ucc_rank_t rank, ucc_memory_type_t mem_type,
    void *context, ucc_tl_mlx5_mcast_p2p_completion_obj_t *obj)
{
    return ucc_tl_mlx5_mcast_do_p2p_bcast_nb(
        src, size, rank, mem_type, context, obj, 1);
}

ucc_status_t ucc_tl_mlx5_mcast_p2p_recv_nb(
    void *dst, size_t size, ucc_rank_t rank, ucc_memory_type_t mem_type,
    void *context, ucc_tl_mlx5_mcast_p2p_completion_obj_t *obj)
{
    return ucc_tl_mlx5_mcast_do_p2p_bcast_nb(
        dst, size, rank, mem_type, context, obj, 0);
}

ucc_status_t ucc_tl_mlx5_one_sided_p2p_put(void* src, void* remote_addr, size_t length,
                                           uint32_t lkey, uint32_t rkey, ucc_rank_t target_rank,
                                           uint64_t wr_id, ucc_tl_mlx5_mcast_coll_comm_t *comm)
{
    struct ibv_send_wr  swr = {0};
    struct ibv_sge      ssg = {0};
    struct ibv_send_wr *bad_wr;
    int                 rc;

    if (UINT32_MAX < length) {
        tl_error(comm->lib, "msg too large for p2p put");
        return UCC_ERR_NOT_SUPPORTED;
    }

    ssg.addr                = (uint64_t)src;
    ssg.length              = (uint32_t)length;
    ssg.lkey                = lkey;
    swr.sg_list             = &ssg;
    swr.num_sge             = 1;

    swr.opcode              = IBV_WR_RDMA_WRITE;
    swr.wr_id               = wr_id;
    swr.send_flags          = IBV_SEND_SIGNALED;
    swr.wr.rdma.remote_addr = (uint64_t)remote_addr;
    swr.wr.rdma.rkey        = rkey;
    swr.next                = NULL;

    tl_trace(comm->lib, "RDMA WRITE to rank %d size length %ld remote address %p rkey %d lkey %d src %p",
             target_rank, length, remote_addr, rkey, lkey, src);

    if (0 != (rc = ibv_post_send(comm->mcast.rc_qp[target_rank], &swr, &bad_wr))) {
        tl_error(comm->lib, "RDMA Write failed rc %d rank %d remote addresss %p rkey %d",
                 rc, target_rank, remote_addr, rkey);
        return UCC_ERR_NO_MESSAGE;
    }

    return UCC_OK;
}

ucc_status_t ucc_tl_mlx5_one_sided_p2p_get(void* src, void* remote_addr, size_t length,
                                           uint32_t lkey, uint32_t rkey, ucc_rank_t target_rank,
                                           uint64_t wr_id, ucc_tl_mlx5_mcast_coll_comm_t *comm)
{
    struct ibv_send_wr  swr = {0};
    struct ibv_sge      ssg = {0};
    struct ibv_send_wr *bad_wr;
    int                 rc;

    if (UINT32_MAX < length) {
        tl_error(comm->lib, "msg too large for p2p get");
        return UCC_ERR_NOT_SUPPORTED;
    }

    ssg.addr                = (uint64_t)src;
    ssg.length              = (uint32_t)length;
    ssg.lkey                = lkey;
    swr.sg_list             = &ssg;
    swr.num_sge             = 1;

    swr.opcode              = IBV_WR_RDMA_READ;
    swr.wr_id               = wr_id;
    swr.send_flags          = IBV_SEND_SIGNALED;
    swr.wr.rdma.remote_addr = (uint64_t)remote_addr;
    swr.wr.rdma.rkey        = rkey;
    swr.next                = NULL;

    tl_trace(comm->lib, "RDMA READ to rank %d size length %ld remote address %p rkey %d lkey %d src %p",
             target_rank, length, remote_addr, rkey, lkey, src);

    if (0 != (rc = ibv_post_send(comm->mcast.rc_qp[target_rank], &swr, &bad_wr))) {
        tl_error(comm->lib, "RDMA Read failed rc %d rank %d remote addresss %p rkey %d",
                 rc, target_rank, remote_addr, rkey);
        return UCC_ERR_NO_MESSAGE;
    }

    return UCC_OK;
}
