/**
 * Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#ifndef UCC_SERVICE_COLL_H_
#define UCC_SERVICE_COLL_H_

#include "ucc/api/ucc.h"
#include "components/tl/ucc_tl.h"

typedef struct ucc_service_coll_req {
    ucc_coll_task_t *task;
    ucc_team_t      *team;
    void *           data;
    ucc_subset_t     subset;
} ucc_service_coll_req_t;

ucc_status_t ucc_service_allreduce(ucc_team_t *team, void *sbuf, void *rbuf,
                                   ucc_datatype_t dt, size_t count,
                                   ucc_reduction_op_t op, ucc_subset_t subset,
                                   ucc_service_coll_req_t **req);

/* Largest key, the team ids above it are left to the tags a TL reserves */
#define UCC_SERVICE_COLL_KEY_MAX  32751
/* Not a key: the post shares the tag of the unkeyed service collectives */
#define UCC_SERVICE_COLL_KEY_NONE UINT16_MAX

/* Service allreduce over ctx->service_team, addressing context ranks;
   posts with different @key do not match each other, KEY_NONE shares a tag */
ucc_status_t ucc_service_allreduce_ctx(ucc_team_t *team, void *sbuf,
                                       void *rbuf, ucc_datatype_t dt,
                                       size_t count, ucc_reduction_op_t op,
                                       ucc_subset_t subset, uint16_t key,
                                       ucc_service_coll_req_t **req);

ucc_status_t ucc_service_allgather(ucc_team_t *team, void *sbuf, void *rbuf,
                                   size_t msgsize, ucc_subset_t subset,
                                   ucc_service_coll_req_t **req);

ucc_status_t ucc_service_bcast(ucc_team_t *team, void *buf, size_t msgsize,
                               ucc_rank_t root, ucc_subset_t subset,
                               ucc_service_coll_req_t **req);

ucc_status_t ucc_service_coll_test(ucc_service_coll_req_t *req);

ucc_status_t ucc_service_coll_finalize(ucc_service_coll_req_t *req);

ucc_status_t ucc_internal_oob_init(ucc_team_t *team, ucc_subset_t subset,
                                   ucc_team_oob_coll_t *oob);

void ucc_internal_oob_finalize(ucc_team_oob_coll_t *oob);

ucc_status_t ucc_collective_finalize_internal(ucc_coll_task_t *task);

/**
 * Create datatype validation schedule for rooted collectives
 *
 * This function checks if datatype validation is needed and creates a schedule
 * with validation logic if required. If validation is not needed, returns the
 * original task unchanged.
 *
 * @param team The UCC team
 * @param task The actual collective task (already created by TL/CL)
 * @param status_out If non-NULL, set to the error status when returning NULL
 * @return Schedule with validation (as ucc_coll_task_t*), or original task, or NULL on error
 */
ucc_coll_task_t* ucc_service_dt_check(ucc_team_t *team, ucc_coll_task_t *task,
                                      ucc_status_t *status_out);

#endif
