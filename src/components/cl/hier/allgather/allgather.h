/**
 * SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef UCC_CL_HIER_ALLGATHER_H_
#define UCC_CL_HIER_ALLGATHER_H_
#include "../cl_hier.h"

enum
{
    UCC_CL_HIER_ALLGATHER_ALG_GAB,
    UCC_CL_HIER_ALLGATHER_ALG_LAST,
};

extern ucc_base_coll_alg_info_t
    ucc_cl_hier_allgather_algs[UCC_CL_HIER_ALLGATHER_ALG_LAST + 1];

#define UCC_CL_HIER_ALLGATHER_DEFAULT_ALG_SELECT_STR "allgather:0-8m:host:@gab"

ucc_status_t ucc_cl_hier_allgather_init(ucc_base_coll_args_t *coll_args,
                                        ucc_base_team_t      *team,
                                        ucc_coll_task_t     **task);

static inline int ucc_cl_hier_allgather_alg_from_str(const char *str)
{
    int i;

    for (i = 0; i < UCC_CL_HIER_ALLGATHER_ALG_LAST; i++) {
        if (0 == strcasecmp(str, ucc_cl_hier_allgather_algs[i].name)) {
            break;
        }
    }
    return i;
}

#endif
