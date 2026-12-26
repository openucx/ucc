/**
 * Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#include "allgatherv/allgatherv.h"
#include "allgather/allgather.h"

/* The exchange needs the size of an element. A user-defined datatype has one
   only if it is contiguous. */
#define DT_HAS_SIZE(_dt) (UCC_DT_IS_PREDEFINED(_dt) || UCC_DT_IS_CONTIG(_dt))

/* Knomial receives the blocks of several ranks in one message, so it needs a
   dst buffer where block i starts at the sum of the counts before it.
   Displacements are local to a rank. A rank that passed other displacements
   runs the same exchange as its peers on a scratch buffer and then copies
   each block to its displacement. */

static ucc_status_t ucc_tl_ucp_allgatherv_knomial_scratch_start(
    ucc_coll_task_t *coll_task)
{
    ucc_tl_ucp_task_t *task = ucc_derived_of(coll_task, ucc_tl_ucp_task_t);

    task->allgather_kn.unpack_rank = UCC_RANK_INVALID;
    return ucc_tl_ucp_allgather_knomial_start(coll_task);
}

/* Copies the blocks out of the scratch one by one, starting at unpack_rank */
static ucc_status_t ucc_tl_ucp_allgatherv_knomial_unpack(
    ucc_tl_ucp_task_t *task)
{
    ucc_tl_ucp_context_t     *ctx     = TASK_CTX(task);
    ucc_coll_args_t          *args    = &TASK_ARGS(task);
    ucc_coll_buffer_info_v_t *dst     = &args->dst.info_v;
    size_t                    dt_size = ucc_dt_size(dst->datatype);
    size_t                    count, disp, offset;
    ucc_status_t              status;
    ucc_rank_t                i;

    offset = ucc_buffer_vector_block_offset(
        dst->counts,
        UCC_COLL_ARGS_COUNT64(args),
        task->allgather_kn.unpack_rank);
    while (1) {
        if (task->allgather_kn.copy_task != NULL) {
            status = ctx->copy.test(ctx, task->allgather_kn.copy_task);
            if (status > 0) {
                return UCC_INPROGRESS;
            }
            ctx->copy.finalize(task->allgather_kn.copy_task);
            task->allgather_kn.copy_task = NULL;
            if (ucc_unlikely(status < 0)) {
                tl_error(
                    UCC_TASK_LIB(task), "failed to copy from scratch buffer");
                return status;
            }
        }
        if (task->allgather_kn.unpack_rank == task->subset.map.ep_num) {
            return UCC_OK;
        }
        i     = task->allgather_kn.unpack_rank++;
        count = ucc_coll_args_get_count(args, dst->counts, i);
        if (count == 0) {
            /* the displacement of a zero-count rank is unused */
            continue;
        }
        disp   = ucc_coll_args_get_displacement(args, dst->displacements, i);
        status = ctx->copy.post(
            PTR_OFFSET(task->allgather_kn.user_dst, disp * dt_size),
            dst->mem_type,
            NULL,
            PTR_OFFSET(dst->buffer, offset * dt_size),
            dst->mem_type,
            NULL,
            count * dt_size,
            task,
            &task->allgather_kn.copy_task);
        if (ucc_unlikely(UCC_OK != status)) {
            return status;
        }
        offset += count;
    }
}

static void ucc_tl_ucp_allgatherv_knomial_scratch_progress(
    ucc_coll_task_t *coll_task)
{
    ucc_tl_ucp_task_t *task = ucc_derived_of(coll_task, ucc_tl_ucp_task_t);

    if (task->allgather_kn.unpack_rank == UCC_RANK_INVALID) {
        ucc_tl_ucp_allgather_knomial_progress(coll_task);
        if (UCC_OK != task->super.status) {
            return;
        }
        /* the exchange is done */
        task->allgather_kn.unpack_rank = 0;
    }
    task->super.status = ucc_tl_ucp_allgatherv_knomial_unpack(task);
}

static ucc_status_t ucc_tl_ucp_allgatherv_knomial_scratch_finalize(
    ucc_coll_task_t *coll_task)
{
    ucc_tl_ucp_task_t *task = ucc_derived_of(coll_task, ucc_tl_ucp_task_t);
    ucc_status_t       free_status, status;

    free_status = ucc_mc_free(task->allgather_kn.scratch_header);
    if (ucc_unlikely(UCC_OK != free_status)) {
        tl_error(UCC_TASK_LIB(task), "failed to free scratch buffer");
    }

    status = ucc_tl_ucp_coll_finalize(coll_task);
    return (UCC_OK != free_status) ? free_status : status;
}

static ucc_status_t ucc_tl_ucp_allgatherv_knomial_scratch_init(
    ucc_tl_ucp_task_t *task)
{
    ucc_coll_args_t          *args    = &TASK_ARGS(task);
    ucc_coll_buffer_info_v_t *dst     = &args->dst.info_v;
    ucc_rank_t                rank    = task->subset.myrank;
    size_t                    dt_size = ucc_dt_size(dst->datatype);
    size_t                    count, disp;
    ucc_status_t              status;

    count = ucc_coll_args_get_total_count(
        args, dst->counts, task->subset.map.ep_num);
    if (count == 0) {
        /* all blocks are empty, there is nothing to copy */
        return UCC_OK;
    }

    status = ucc_mc_alloc(
        &task->allgather_kn.scratch_header, count * dt_size, dst->mem_type);
    if (ucc_unlikely(UCC_OK != status)) {
        tl_error(UCC_TASK_LIB(task), "failed to allocate scratch buffer");
        return status;
    }

    task->allgather_kn.user_dst = dst->buffer;
    dst->buffer                 = task->allgather_kn.scratch_header->addr;
    /* the user's memh covers the user's buffer, not the scratch */
    task->allgather_kn.dst_memh = NULL;

    if (UCC_IS_INPLACE(*args)) {
        /* The rank's own block sits at its displacement in the user's buffer.
           Make it the src of a regular call on the scratch, so that knomial
           copies it in. The displacement of a zero-count rank is unused. */
        count = ucc_coll_args_get_count(args, dst->counts, rank);
        disp  = (count == 0) ? 0
                             : ucc_coll_args_get_displacement(
                                  args, dst->displacements, rank);
        args->src.info.buffer = PTR_OFFSET(
            task->allgather_kn.user_dst, disp * dt_size);
        args->src.info.count    = count;
        args->src.info.datatype = dst->datatype;
        args->src.info.mem_type = dst->mem_type;
        args->flags &= ~UCC_COLL_ARGS_FLAG_IN_PLACE;
    }

    if (TASK_CTX(task)->cfg.local_copy_type == UCC_TL_UCP_LOCAL_COPY_TYPE_EC) {
        task->super.flags |= UCC_COLL_TASK_FLAG_EXECUTOR;
    }

    task->super.post     = ucc_tl_ucp_allgatherv_knomial_scratch_start;
    task->super.progress = ucc_tl_ucp_allgatherv_knomial_scratch_progress;
    task->super.finalize = ucc_tl_ucp_allgatherv_knomial_scratch_finalize;
    return UCC_OK;
}

ucc_status_t ucc_tl_ucp_allgatherv_knomial_init(ucc_base_coll_args_t *coll_args,
                                                ucc_base_team_t *team,
                                                ucc_coll_task_t **task_h)
{
    ucc_tl_ucp_team_t *tl_team = ucc_derived_of(team, ucc_tl_ucp_team_t);
    ucc_rank_t         tsize   = UCC_TL_TEAM_SIZE(tl_team);
    ucc_coll_args_t   *args    = &coll_args->args;
    ucc_tl_ucp_task_t *task;
    ucc_status_t       status;

    if (!DT_HAS_SIZE(args->dst.info_v.datatype) ||
        (!UCC_IS_INPLACE(*args) && !DT_HAS_SIZE(args->src.info.datatype))) {
        tl_error(
            UCC_TL_TEAM_LIB(tl_team),
            "non-contiguous user defined datatype is not supported");
        return UCC_ERR_NOT_SUPPORTED;
    }

    status = ucc_tl_ucp_allgather_knomial_init(coll_args, team, task_h);
    if (UCC_OK != status || ucc_coll_args_is_disp_contig(args, tsize)) {
        return status;
    }

    task   = ucc_derived_of(*task_h, ucc_tl_ucp_task_t);
    status = ucc_tl_ucp_allgatherv_knomial_scratch_init(task);
    if (ucc_unlikely(UCC_OK != status)) {
        ucc_tl_ucp_put_task(task);
    }
    return status;
}
