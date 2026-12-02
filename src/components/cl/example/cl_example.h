/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

/* Reference CL component for vendors. It is a copy of cl/basic: it creates
   one TL team per enabled TL on the full core team and selects the best TL
   per collective by score. Use it as a template for a new CL:
     - copy this directory to src/components/cl/<name>, rename symbols
     - pick a default score not used by another CL
     - get the TL team scope from ctx->super.scope (never hard-code it)
     - set UCC_BASE_TEAM_FLAG_SUBGROUP on TL teams that cover a subgroup
   This directory is a template: autogen.sh skips it, so it is never built.
   The renamed copy is picked up by autogen.sh automatically. */

#ifndef UCC_CL_EXAMPLE_H_
#define UCC_CL_EXAMPLE_H_
#include "components/cl/ucc_cl.h"
#include "components/cl/ucc_cl_log.h"
#include "components/tl/ucc_tl.h"
#include "coll_score/ucc_coll_score.h"

#ifndef UCC_CL_EXAMPLE_DEFAULT_SCORE
#define UCC_CL_EXAMPLE_DEFAULT_SCORE 5
#endif

typedef struct ucc_cl_example_iface {
    ucc_cl_iface_t super;
} ucc_cl_example_iface_t;
/* Extern iface should follow the pattern: ucc_cl_<cl_name> */
extern ucc_cl_example_iface_t ucc_cl_example;

typedef struct ucc_cl_example_lib_config {
    ucc_cl_lib_config_t super;
} ucc_cl_example_lib_config_t;

typedef struct ucc_cl_example_context_config {
    ucc_cl_context_config_t super;
} ucc_cl_example_context_config_t;

typedef struct ucc_cl_example_lib {
    ucc_cl_lib_t super;
} ucc_cl_example_lib_t;
UCC_CLASS_DECLARE(
    ucc_cl_example_lib_t, const ucc_base_lib_params_t *,
    const ucc_base_config_t *);

typedef struct ucc_cl_example_context {
    ucc_cl_context_t super;
} ucc_cl_example_context_t;
UCC_CLASS_DECLARE(
    ucc_cl_example_context_t, const ucc_base_context_params_t *,
    const ucc_base_config_t *);

typedef struct ucc_cl_example_team {
    ucc_cl_team_t            super;
    ucc_team_multiple_req_t *team_create_req;
    ucc_tl_team_t          **tl_teams;
    unsigned                 n_tl_teams;
    ucc_coll_score_t        *score;
    ucc_score_map_t         *score_map;
} ucc_cl_example_team_t;
UCC_CLASS_DECLARE(
    ucc_cl_example_team_t, ucc_base_context_t *,
    const ucc_base_team_params_t *);

#define UCC_CL_EXAMPLE_TEAM_CTX(_team)                                         \
    (ucc_derived_of((_team)->super.super.context, ucc_cl_example_context_t))

#endif
