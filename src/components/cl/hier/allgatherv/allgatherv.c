/**
 * SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
 * Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "allgatherv.h"
#include "unpack.h"
#include "../cl_hier_coll.h"
#include "core/ucc_team.h"

#define MAX_ALLGATHERV_TASKS 4

ucc_base_coll_alg_info_t
    ucc_cl_hier_allgatherv_algs[UCC_CL_HIER_ALLGATHERV_ALG_LAST + 1] = {
        [UCC_CL_HIER_ALLGATHERV_ALG_GAB] =
            {.id   = UCC_CL_HIER_ALLGATHERV_ALG_GAB,
             .name = "gab",
             .desc = "gatherv + allgatherv + bcast"},
        [UCC_CL_HIER_ALLGATHERV_ALG_LAST] = {
            .id = 0, .name = NULL, .desc = NULL}};

static ucc_status_t ucc_cl_hier_allgatherv_start(ucc_coll_task_t *task)
{
    UCC_CL_HIER_PROFILE_REQUEST_EVENT(task, "cl_hier_allgatherv_start", 0);
    return ucc_schedule_start(task);
}

static ucc_status_t ucc_cl_hier_allgatherv_finalize(ucc_coll_task_t *task)
{
    ucc_schedule_t         *schedule    = ucc_derived_of(task, ucc_schedule_t);
    ucc_cl_hier_schedule_t *cl_schedule = ucc_derived_of(task,
                                                         ucc_cl_hier_schedule_t);
    ucc_status_t            status;

    ucc_mc_free(cl_schedule->scratch);

    UCC_CL_HIER_PROFILE_REQUEST_EVENT(task, "cl_hier_allgatherv_finalize", 0);
    status = ucc_schedule_finalize(task);
    ucc_cl_hier_put_schedule(schedule);
    return status;
}

/* Return team_rank's node leader in team space */
static inline ucc_status_t find_leader_rank(ucc_base_team_t *team,
                                            ucc_rank_t       team_rank,
                                            ucc_rank_t      *rank_out)
{
    ucc_cl_hier_team_t *cl_team      = ucc_derived_of(team, ucc_cl_hier_team_t);
    ucc_team_t         *core_team    = cl_team->super.super.params.team;
    ucc_rank_t         *node_leaders = NULL;
    ucc_status_t        status;

    ucc_assert(team_rank < UCC_CL_TEAM_SIZE(cl_team));
    ucc_assert(SBGP_EXISTS(cl_team, NODE_LEADERS));

    status = ucc_topo_get_node_leaders(core_team->topo, &node_leaders);
    if (UCC_OK != status) {
        cl_error(team->context->lib, "Could not get node leaders");
        return status;
    }

    *rank_out = node_leaders[team_rank];
    return UCC_OK;
}

/* Check if the ranks are block ordered. If they aren't, we'll need to
   unpack the data after the allgatherv into the right position, even if the
   dst buffer is contiguous */
static inline ucc_status_t is_block_ordered(ucc_cl_hier_team_t *cl_team, int *ordered)
{
    ucc_topo_t  *topo             = cl_team->super.super.params.team->topo;
    ucc_sbgp_t  *all_nodes        = NULL;
    int          is_block_ordered = 1;
    int          n_nodes;
    ucc_status_t status;
    ucc_rank_t   prev_rank, curr_rank;
    ucc_rank_t   i, j;

    if (cl_team->is_block_ordered != -1) {
        is_block_ordered = cl_team->is_block_ordered;
    } else {
        status = ucc_topo_get_all_nodes(topo, &all_nodes, &n_nodes);
        if (status != UCC_OK) {
            return status;
        }

        // For each node, check if its ranks are consecutive in team order
        for (i = 0; i < n_nodes; i++) {
            if (all_nodes[i].status == UCC_SBGP_ENABLED
                && all_nodes[i].group_size > 1) {
                // Get first rank in this node
                prev_rank = ucc_ep_map_eval(all_nodes[i].map, 0);

                // Check if all other ranks are consecutive
                for (j = 1; j < all_nodes[i].group_size; j++) {
                    curr_rank = ucc_ep_map_eval(all_nodes[i].map, j);

                    // If ranks are not consecutive, not block ordered
                    if (curr_rank != prev_rank + 1) {
                        is_block_ordered = 0;
                        goto break_outer;
                    }
                    prev_rank = curr_rank;
                }
            }
        }

break_outer:
        // Save for next time
        cl_team->is_block_ordered = is_block_ordered;
    }

    *ordered = is_block_ordered;

    return UCC_OK;
}

UCC_CL_HIER_PROFILE_FUNC(ucc_status_t, ucc_cl_hier_allgatherv_init,
                         (coll_args, team, task),
                         ucc_base_coll_args_t *coll_args, ucc_base_team_t *team,
                         ucc_coll_task_t **task)
{
    ucc_cl_hier_team_t     *cl_team          = ucc_derived_of(team,
                                                              ucc_cl_hier_team_t);
    ucc_coll_task_t        *tasks[MAX_ALLGATHERV_TASKS]
                                             = {NULL};
    ucc_rank_t              rank             = UCC_CL_TEAM_RANK(cl_team);
    ucc_rank_t              node_sbgp_size   = SBGP_SIZE(cl_team, NODE);
    ucc_rank_t              leader_sbgp_size = SBGP_SIZE(cl_team, NODE_LEADERS);
    ucc_rank_t              team_size        = UCC_CL_TEAM_SIZE(cl_team);
    ucc_topo_t             *topo             = team->params.team->topo;
    ucc_aint_t             *node_disps       = NULL;
    ucc_count_t            *node_counts      = NULL;
    ucc_aint_t             *leader_disps     = NULL;
    ucc_count_t            *leader_counts    = NULL;
    int                     is_allgather     = (coll_args->args.coll_type ==
                                                UCC_COLL_TYPE_ALLGATHER);
    uint64_t               *ag_counts_disps  = NULL;
    size_t                  ag_counts_disps_size = is_allgather
        ? 2 * (size_t)team_size * sizeof(uint64_t) : 0;
    size_t                  dt_size;
    int                     in_place         = 0;
    int                     is_contig        = 1;
    size_t                  disp_counter     = 0;
    size_t                  total_count      = 0;
    ucc_schedule_t         *schedule;
    ucc_cl_hier_schedule_t *cl_schedule;
    ucc_status_t            status;
    ucc_base_coll_args_t    args, args_old;
    int                     n_tasks, i;
    size_t                  scratch_size;
    size_t                  node_counts_size;
    size_t                  node_disps_size;
    size_t                  leader_counts_size;
    size_t                  leader_disps_size;
    void                   *buffer;
    void                   *scratch_tail;
    void                   *node_gathered_data;
    ucc_rank_t              leader_team_rank;
    ucc_rank_t              leader_sbgp_rank;
    ucc_rank_t              team_rank;
    size_t                  leader_old_count;
    size_t                  add_count, new_count;
    int                     block_ordered;
    int                     ldr_sbgp_only;
    int                     leader_counts_uniform = 0;
    size_t                  first_leader_count    = 0;

    memcpy(&args, coll_args, sizeof(args));
    if (is_allgather) {
        total_count                   = coll_args->args.dst.info.count;
        args.args.dst.info_v.buffer   = coll_args->args.dst.info.buffer;
        args.args.dst.info_v.datatype = coll_args->args.dst.info.datatype;
        args.args.dst.info_v.mem_type = coll_args->args.dst.info.mem_type;
        args.args.mask               |= UCC_COLL_ARGS_FIELD_FLAGS;
        args.args.flags              |= UCC_COLL_ARGS_FLAG_COUNT_64BIT |
                                        UCC_COLL_ARGS_FLAG_DISPLACEMENTS_64BIT;
    }

    in_place = UCC_IS_INPLACE(args.args);
    dt_size  = ucc_dt_size(args.args.dst.info_v.datatype);

    if (args.args.dst.info_v.mem_type != UCC_MEMORY_TYPE_HOST ||
        (!in_place && args.args.src.info.mem_type != UCC_MEMORY_TYPE_HOST) ||
        UCC_IS_PERSISTENT(args.args) ||
        UCC_COLL_ARGS_ACTIVE_SET(&args.args)) {
        return UCC_ERR_NOT_SUPPORTED;
    }

    schedule = &ucc_cl_hier_get_schedule(cl_team)->super.super;
    if (ucc_unlikely(!schedule)) {
        return UCC_ERR_NO_MEMORY;
    }
    cl_schedule = ucc_derived_of(schedule, ucc_cl_hier_schedule_t);

    n_tasks   = 0;
    UCC_CHECK_GOTO(is_block_ordered(cl_team, &block_ordered), free_sched, status);
    is_contig = block_ordered &&
        (is_allgather || ucc_coll_args_is_disp_contig(&args.args, team_size));

    /* handle the case where this rank may be the only one on this node */
    ldr_sbgp_only = !SBGP_ENABLED(cl_team, NODE) && SBGP_ENABLED(cl_team, NODE_LEADERS);
    node_counts_size   = node_sbgp_size * sizeof(ucc_count_t);
    node_disps_size    = node_sbgp_size * sizeof(ucc_aint_t);
    leader_counts_size = leader_sbgp_size * sizeof(ucc_count_t);
    leader_disps_size  = leader_sbgp_size * sizeof(ucc_aint_t);
    if (!is_allgather) {
        total_count = ucc_coll_args_get_total_count(&args.args,
                            args.args.dst.info_v.counts, team_size);
    }
    /* Keep the 64-bit count/displacement arrays ahead of the data buffer,
       whose size is not a multiple of 8, so they stay aligned */
    scratch_size       = node_counts_size + node_disps_size
                         + leader_counts_size + leader_disps_size
                         + ag_counts_disps_size;
    /* If the dst buf isn't contig, allocate and work on a contig scratch buffer */
    scratch_size      += (is_contig ? 0 : (total_count * dt_size));

    UCC_CHECK_GOTO(
        ucc_mc_alloc(&cl_schedule->scratch, scratch_size, UCC_MEMORY_TYPE_HOST),
        free_sched, status);
    memset(cl_schedule->scratch->addr, 0, scratch_size);

    node_counts        = PTR_OFFSET(cl_schedule->scratch->addr, 0);
    node_disps         = PTR_OFFSET(node_counts, node_counts_size);
    leader_counts      = PTR_OFFSET(node_disps, node_disps_size);
    leader_disps       = PTR_OFFSET(leader_counts, leader_counts_size);
    scratch_tail       = PTR_OFFSET(leader_disps, leader_disps_size +
                                    ag_counts_disps_size);
    if (is_allgather) {
        ag_counts_disps = PTR_OFFSET(leader_disps, leader_disps_size);
        for (i = 0; i < team_size; i++) {
            ag_counts_disps[i] =
                ucc_buffer_block_count(total_count, team_size, i);
            ag_counts_disps[team_size + i] =
                ucc_buffer_block_offset(total_count, team_size, i);
        }
        args.args.dst.info_v.counts        = (ucc_count_t *)ag_counts_disps;
        args.args.dst.info_v.displacements =
            (ucc_aint_t *)(ag_counts_disps + team_size);
    }
    UCC_CHECK_GOTO(ucc_schedule_init(schedule, &args, team), free_scratch, status);
    memcpy(&args_old, &args, sizeof(args_old));
    if (is_contig) {
        buffer         = args.args.dst.info_v.buffer;
    } else {
        buffer         = scratch_tail;
    }
    node_gathered_data = NULL;

    /* If node ldr sbgp exists, calculate leader_counts, leader_disps, and set
       the dst buffer of the gatherv to the right displacements for the in-place
       node-leader allgatherv.
       Calculate this on non-node-leader ranks as well for the unpack phase */
    if((SBGP_ENABLED(cl_team, NODE) && SBGP_EXISTS(cl_team, NODE_LEADERS)) || ldr_sbgp_only) {
        /* Sum up the counts on each node to get the count for each node leader */
        for (i = 0; i < team_size; i++) {
            UCC_CHECK_GOTO(
                find_leader_rank(team, i, &leader_team_rank),
                free_scratch, status);
            leader_sbgp_rank = ucc_ep_map_local_rank(
                                            SBGP_MAP(cl_team, NODE_LEADERS),
                                            leader_team_rank);
            leader_old_count = ucc_coll_args_get_count(
                                            &args.args, leader_counts,
                                            leader_sbgp_rank);
            add_count        = ucc_coll_args_get_count(
                                            &args.args,
                                            args.args.dst.info_v.counts, i);
            new_count        = add_count + leader_old_count;
            ucc_coll_args_set_count(&args.args, leader_counts,
                                    leader_sbgp_rank, new_count);
        }

        /* Calculate leader_disps by adding each count to disp_counter to make
           a contiguous chunk */
        disp_counter = 0;
        for (i = 0; i < leader_sbgp_size; i++) {
            ucc_coll_args_set_displacement(&args.args, leader_disps,
                                            i, disp_counter);
            disp_counter += ucc_coll_args_get_count(&args.args,
                                                    leader_counts,
                                                    i);
        }

        if (is_allgather) {
            leader_counts_uniform = 1;
            first_leader_count    = leader_sbgp_size > 0
                                        ? ucc_coll_args_get_count(&args.args,
                                                                  leader_counts, 0)
                                        : 0;
            for (i = 1; i < leader_sbgp_size; i++) {
                if (ucc_coll_args_get_count(&args.args, leader_counts, i) !=
                    first_leader_count) {
                    leader_counts_uniform = 0;
                    break;
                }
            }
        }

        if (SBGP_ENABLED(cl_team, NODE_LEADERS)) {
            node_gathered_data = PTR_OFFSET(buffer,
                                            dt_size *
                                                ucc_coll_args_get_displacement(
                                                    &args.args,
                                                    leader_disps,
                                                    SBGP_RANK(cl_team, NODE_LEADERS))
                                            );
        }
    }

    if (SBGP_ENABLED(cl_team, NODE)) {
        ucc_assert(n_tasks == 0);
        if (cl_team->top_sbgp == UCC_HIER_SBGP_NODE) {
            args.args.coll_type = UCC_COLL_TYPE_ALLGATHERV;
        } else {
            disp_counter = 0;
            for (i = 0; i < node_sbgp_size; i++) {
                team_rank =
                    ucc_ep_map_eval(SBGP_MAP(cl_team, NODE), i);
                ucc_coll_args_set_count(
                    &args.args, node_counts, i,
                    ucc_coll_args_get_count(&args.args,
                                            args.args.dst.info_v.counts,
                                            team_rank));
                ucc_coll_args_set_displacement(&args.args, node_disps,
                                               i, disp_counter);
                disp_counter += ucc_coll_args_get_count(&args.args,
                                                        node_counts, i);
            }

            if (in_place) {
                args.args.src.info.buffer   =
                    PTR_OFFSET(args.args.dst.info_v.buffer,
                               dt_size * ucc_coll_args_get_displacement(
                                            &args.args,
                                            args.args.dst.info_v.displacements,
                                            rank));
                args.args.src.info.count    =
                    ucc_coll_args_get_count(&args.args,
                                            args.args.dst.info_v.counts,
                                            rank);
                args.args.src.info.datatype = args.args.dst.info_v.datatype;
                args.args.src.info.mem_type = args.args.dst.info_v.mem_type;
            }

            args.args.coll_type                = UCC_COLL_TYPE_GATHERV;
            args.args.root                     = topo->node_leader_rank_id;
            args.args.flags                   &= ~UCC_COLL_ARGS_FLAG_IN_PLACE;
            args.args.dst.info_v.displacements = node_disps;
            args.args.dst.info_v.counts        = node_counts;
            args.args.dst.info_v.buffer        = node_gathered_data;
            /* Indicate to gatherv it can read the dst counts on nonroots */
            args.mask                         |= UCC_BASE_CARGS_NONROOT_INFO;
        }
        UCC_CHECK_GOTO(
            ucc_coll_init(SCORE_MAP(cl_team, NODE), &args, &tasks[n_tasks]),
            free_scratch, status);
        n_tasks++;
    }

    args = args_old;

    /* Need to pack in case it's not inplace or the buf isnt contig and we didnt do the gatherv */
    if (ldr_sbgp_only) {
        /* Linter assumes true for ldr_sbgp_only, but takes false branch for
            if (SBGP_ENABLED(cl_team, NODE_LEADERS)) node_gathered_data = ... */
        ucc_assert(node_gathered_data != NULL);
        if (!in_place) {
            //NOLINTNEXTLINE
            memcpy(node_gathered_data, args.args.src.info.buffer, args.args.src.info.count * ucc_dt_size(args.args.src.info.datatype));
        } else if (!is_contig) {
            //NOLINTNEXTLINE
            memcpy(node_gathered_data,
                PTR_OFFSET(args.args.dst.info_v.buffer,
                            dt_size * ucc_coll_args_get_displacement(&args.args, args.args.dst.info_v.displacements, rank)),
                dt_size * ucc_coll_args_get_count(&args.args, args.args.dst.info_v.counts, rank));
        }
    }

    if (SBGP_ENABLED(cl_team, NODE_LEADERS)) {
        ucc_assert(cl_team->top_sbgp == UCC_HIER_SBGP_NODE_LEADERS);
        args.args.mask  |= UCC_COLL_ARGS_FIELD_FLAGS;
        args.args.flags |= UCC_COLL_ARGS_FLAG_IN_PLACE;
        if (is_allgather && leader_counts_uniform) {
            args.args.coll_type        = UCC_COLL_TYPE_ALLGATHER;
            args.args.dst.info.buffer   = buffer;
            args.args.dst.info.count    = first_leader_count * leader_sbgp_size;
            args.args.dst.info.datatype = args_old.args.dst.info_v.datatype;
            args.args.dst.info.mem_type = args_old.args.dst.info_v.mem_type;
        } else {
            args.args.coll_type                = UCC_COLL_TYPE_ALLGATHERV;
            args.args.flags                   |= UCC_COLL_ARGS_FLAG_CONTIG_DST_BUFFER;
            args.args.dst.info_v.buffer        = buffer;
            args.args.dst.info_v.displacements = leader_disps;
            args.args.dst.info_v.counts        = leader_counts;
        }
        UCC_CHECK_GOTO(ucc_coll_init(SCORE_MAP(cl_team, NODE_LEADERS), &args,
                                     &tasks[n_tasks]),
                       free_scratch, status);
        n_tasks++;
    }

    if (cl_team->top_sbgp != UCC_HIER_SBGP_NODE) {
        args                        = args_old;
        if (SBGP_ENABLED(cl_team, NODE)) {
            args.args.coll_type         = UCC_COLL_TYPE_BCAST;
            args.args.mask             |= UCC_COLL_ARGS_FIELD_FLAGS;
            args.args.flags            |= UCC_COLL_ARGS_FLAG_IN_PLACE;
            args.args.root              = topo->node_leader_rank_id;
            args.args.src.info.buffer   = buffer;
            args.args.src.info.count    = total_count;
            args.args.src.info.datatype = args_old.args.dst.info_v.datatype;
            args.args.src.info.mem_type = args_old.args.dst.info_v.mem_type;

            /* If using tl_shm and the shmem segment size is less than total_count,
            this node-level bcast will cause the allgatherv to fail and fall back */
            UCC_CHECK_GOTO(
                ucc_coll_init(SCORE_MAP(cl_team, NODE), &args, &tasks[n_tasks]),
                free_scratch, status);
            n_tasks++;
        }

        if (!is_contig) {
            args                          = args_old;
            args.args.src.info_v.datatype = args.args.dst.info_v.datatype;
            args.args.src.info_v.mem_type = args.args.dst.info_v.mem_type;
            args.args.src.info_v.buffer   = buffer;

            // Pass leader_disps and leader_counts through src.info_v for unpack
            args.args.src.info_v.displacements = leader_disps;
            args.args.src.info_v.counts        = leader_counts;

            UCC_CHECK_GOTO(
                ucc_cl_hier_allgatherv_unpack_init(&args, team, &tasks[n_tasks]),
                free_scratch, status);
            n_tasks++;
        }
    }

    UCC_CHECK_GOTO(ucc_event_manager_subscribe(
                       &schedule->super, UCC_EVENT_SCHEDULE_STARTED, tasks[0],
                       ucc_task_start_handler),
                   free_scratch, status);
    UCC_CHECK_GOTO(
        ucc_schedule_add_task(schedule, tasks[0]), free_scratch, status);
    for (i = 1; i < n_tasks; i++) {
        UCC_CHECK_GOTO(
            ucc_event_manager_subscribe(tasks[i - 1], UCC_EVENT_COMPLETED,
                                        tasks[i], ucc_task_start_handler),
            free_scratch, status);
        UCC_CHECK_GOTO(
            ucc_schedule_add_task(schedule, tasks[i]), free_scratch, status);
    }

    schedule->super.flags   |= UCC_COLL_TASK_FLAG_EXECUTOR;
    schedule->super.post     = ucc_cl_hier_allgatherv_start;
    schedule->super.finalize = ucc_cl_hier_allgatherv_finalize;
    *task                    = &schedule->super;
    return UCC_OK;

free_scratch:
    ucc_mc_free(cl_schedule->scratch);
free_sched:
    for (i = 0; i < n_tasks; i++) {
        tasks[i]->finalize(tasks[i]);
    }
    ucc_cl_hier_put_schedule(schedule);
    cl_debug(team->context->lib, "failed to init cl hier allgatherv");
    return status;
}
