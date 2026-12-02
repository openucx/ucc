/**
 * Copyright (c) 2001-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#ifndef UCC_COMPONENT_H_
#define UCC_COMPONENT_H_

#include "config.h"
#include "ucc/api/ucc.h"
#include "utils/ucc_compiler_def.h"
#include "utils/ucc_parser.h"

#define UCC_MAX_FRAMEWORK_NAME_LEN 64
#define UCC_MAX_COMPONENT_NAME_LEN 64

/* ABI version of the UCC component (module) interface. Bump this when the
   layout of a struct shared across the module boundary (e.g.
   ucc_base_team_params_t) changes in a way that is incompatible with
   previously built modules. Modules built against a different version are
   rejected at load time, so an in-place upgrade cannot silently mix old and
   new module layouts (an old module would read the new team params at the
   wrong offsets). */
#define UCC_COMPONENT_ABI_VERSION 1

/* String suffix (with leading '_') appended to a module's iface symbol to
   form the ABI version symbol the module exports (e.g. ucc_cl_basic ->
   ucc_cl_basic_abi_version). Used by the loader to build the symbol name.
   Must match the literal "_abi_version" suffix in UCC_BASE_IFACE_DECLARE. */
#define UCC_COMPONENT_ABI_VERSION_SUFFIX "_abi_version"

typedef struct ucc_component_iface {
    const char    *name;
    unsigned long  id;
    void          *dl_handle;
    ucc_score_t    score;
} ucc_component_iface_t;

typedef struct ucc_component_framework {
    char                    *framework_name;
    int                      n_components;
    ucc_component_iface_t  **components;
    ucc_config_names_array_t names;
} ucc_component_framework_t;

/* ucc_components_load searches for all available dynamic components
   with the name matching the pattern: libucc_<framework_name>_*.so.
   The search is performed in the ucc_global_config.component_path.
   Each dynamic component must have a component interface structure defined.
   This structure must inherit from ucc_component_iface_t.
   The name of the structure must follow the pattern:
   ucc_<framework_name>_<component_name>. */
ucc_status_t ucc_components_load(const char *framework_name,
                                 ucc_component_framework_t *framework);

/* get the component_iface_t from the initialized framework
   using the iface name. Returns NULL if the iface with the given
   name is not found in the framework. */
ucc_component_iface_t* ucc_get_component(ucc_component_framework_t *framework,
                                         const char *component_name);
ucc_status_t
ucc_component_check_scores_uniq(ucc_component_framework_t *framework);
char* ucc_get_framework_components_list(ucc_component_framework_t *framework,
                                        const char* delimiter);
#endif
