/**
 * Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See file LICENSE for terms.
 */

#include "config.h"
#include <stddef.h>
#include "ucc_context.h"
#include "components/topo/ucc_topo.h"
#include "ucc_team.h"
#include "ucc_team_cache.h"
#include "utils/ucc_proc_info.h"
#include "components/cl/ucc_cl.h"
#include "components/tl/ucc_tl.h"
#include "components/topo/ucc_sysinfo.h"
#include "utils/ucc_malloc.h"
#include "utils/ucc_math.h"
#include "utils/ucc_log.h"
#include "utils/ucc_list.h"
#include "utils/ucc_string.h"
#include "utils/ucc_debug.h"
#include "ucc_progress_queue.h"

/* Team ids kept free for in-flight creates when clamping the cache size */
#define UCC_TEAM_CACHE_ID_HEADROOM 8U
/* The TL that provides the context service team */
#define UCC_CONTEXT_SERVICE_TL     "ucp"

static uint32_t ucc_context_seq_num = 0;
static ucc_config_field_t ucc_context_config_table[] = {
    {"ESTIMATED_NUM_EPS", "0",
     "An optimization hint of how many endpoints will be created on this "
     "context",
     ucc_offsetof(ucc_context_config_t, estimated_num_eps),
     UCC_CONFIG_TYPE_UINT},

    {"LOCK_FREE_PROGRESS_Q", "0",
     "Enable lock free progress queue optimization",
     ucc_offsetof(ucc_context_config_t, lock_free_progress_q),
     UCC_CONFIG_TYPE_UINT},

    {"ESTIMATED_NUM_PPN", "0",
     "An optimization hint of how many endpoints created on this context reside"
     " on the same node",
     ucc_offsetof(ucc_context_config_t, estimated_num_ppn),
     UCC_CONFIG_TYPE_UINT},

    {"TEAM_IDS_POOL_SIZE", "32",
     "Defines the size of the team_id_pool. The number of coexisting unique "
     "team ids for a single process is team_ids_pool_size*64. This parameter "
     "is relevant when internal team id allocation takes place.",
     ucc_offsetof(ucc_context_config_t, team_ids_pool_size),
     UCC_CONFIG_TYPE_UINT},

    {"TEAM_CACHE_ENABLE", "n",
     "Retain destroyed teams so that a later create with identical membership\n"
     "can reuse the already built team. Experimental.",
     ucc_offsetof(ucc_context_config_t, team_cache_enable),
     UCC_CONFIG_TYPE_BOOL},

    {"TEAM_CACHE_MAX_SIZE", "128",
     "Maximum number of teams the team cache of a context tracks, in use or\n"
     "retained. Each of them holds a team id, so this is also clamped by\n"
     "UCC_TEAM_IDS_POOL_SIZE.",
     ucc_offsetof(ucc_context_config_t, team_cache_max_size),
     UCC_CONFIG_TYPE_UINT},

    {"TEAM_CACHE_EVICTION", "fifo",
     "Eviction policy once the team cache is full. Only retained teams are\n"
     "evictable. none - never evict, the new team stays uncached.\n"
     "fifo - evict the oldest retained team. lfu - evict the retained team\n"
     "that ran the fewest collectives.",
     ucc_offsetof(ucc_context_config_t, team_cache_eviction),
     UCC_CONFIG_TYPE_ENUM(ucc_team_cache_eviction_names)},

    {"TEAM_CACHE_DISABLE_LINEAR_CHECK", "n",
     "Trust the 64 bit identity hash alone on lookup and skip the exact\n"
     "membership compare. Faster, but a hash collision would then reuse the\n"
     "wrong team.",
     ucc_offsetof(ucc_context_config_t, team_cache_disable_linear_check),
     UCC_CONFIG_TYPE_BOOL},

    {"TEAM_CACHE_DUMP_STATS", "n",
     "Log team cache statistics (lookups, hits, misses, inserts, evictions)\n"
     "when the context is destroyed.",
     ucc_offsetof(ucc_context_config_t, team_cache_dump_stats),
     UCC_CONFIG_TYPE_BOOL},

    {"TEAM_CACHE_DERIVED", "y",
     "Reuse the shared artifacts of a still live cached team when a create\n"
     "duplicates its membership, as MPI_Comm_dup does. The derived team gets\n"
     "its own team id and borrows the parent membership and topology. When\n"
     "off, such a create is an independent full build. Requires\n"
     "UCC_TEAM_CACHE_ENABLE.",
     ucc_offsetof(ucc_context_config_t, team_cache_derived),
     UCC_CONFIG_TYPE_BOOL},

    {"TEAM_CACHE_RESEAT", "n",
     "Re-adopt a retained derived team of identical membership but a\n"
     "different external id, that is a drifted MPI context id, by re-seating\n"
     "its id and tag domain instead of rebuilding it. Experimental. Requires\n"
     "UCC_TEAM_CACHE_DERIVED and UCC_TEAM_CACHE_AGREEMENT.",
     ucc_offsetof(ucc_context_config_t, team_cache_reseat),
     UCC_CONFIG_TYPE_BOOL},

    {"TEAM_CACHE_AGREEMENT", "y",
     "Agree on the reuse decision across the members of every cacheable team\n"
     "create, which makes reuse safe for overlapping subcommunicators at the\n"
     "cost of one small allreduce per create. Disable only when every rank\n"
     "creates and frees the same teams in the same order: without the\n"
     "agreement nothing is evicted or re-seated. Requires\n"
     "UCC_TEAM_CACHE_ENABLE.",
     ucc_offsetof(ucc_context_config_t, team_cache_agreement),
     UCC_CONFIG_TYPE_BOOL},

    {"INTERNAL_OOB", "1",
     "Use internal OOB transport for team creation. Available for ucc_context "
     "is configured with OOB (global mode). 0 - disable, 1 - try, 2 - force.",
     ucc_offsetof(ucc_context_config_t, internal_oob), UCC_CONFIG_TYPE_UINT},

    {"THROTTLE_PROGRESS", "1000",
     "Throttle UCC progress to every <n>th invocation",
     ucc_offsetof(ucc_context_config_t, throttle_progress),
     UCC_CONFIG_TYPE_UINT},

    {"NET_DEVICES", "all",
     "Specifies which network device(s) to use. The order is not meaningful.\n"
     "\"all\" would use all available devices. Only TLs that support this "
     "parameter will be affected. The parameter is only supported by UCX TL.",
     ucc_offsetof(ucc_context_config_t, net_devices), UCC_CONFIG_TYPE_STRING_ARRAY},

    {"NODE_LOCAL_ID", "auto",
     "An optimization hint for the local identifier on a single node.\n"
     " 'auto' : do not set the hint\n"
     " 'topo' : discover node-local rank via ctx_id/host allgather and topo\n"
     "          when multi-rank OOB is present; single-rank OOB uses 0.\n"
     " <n>    : use the given id.",
     ucc_offsetof(ucc_context_config_t, node_local_id),
     UCC_CONFIG_TYPE_ULUNITS_AUTO_TOPO},

    {NULL}};
UCC_CONFIG_REGISTER_TABLE(ucc_context_config_table, "UCC context", NULL,
                          ucc_context_config_t, &ucc_config_global_list);

ucc_status_t ucc_context_config_read(ucc_lib_info_t *lib, const char *filename,
                                     ucc_context_config_t **config_p)
{
    ucc_cl_context_config_t *cl_config = NULL;
    ucc_tl_context_config_t *tl_config = NULL;
    int                      i;
    ucc_status_t             status;
    ucc_context_config_t    *config;

    if (filename != NULL) {
        ucc_error("read from file is not implemented");
        return UCC_ERR_NOT_IMPLEMENTED;
    }
    config = (ucc_context_config_t *)ucc_malloc(sizeof(ucc_context_config_t),
                                                "ctx_config");
    if (config == NULL) {
        ucc_error("failed to allocate %zd bytes for context config",
                  sizeof(ucc_context_config_t));
        return UCC_ERR_NO_MEMORY;
    }

    status = ucc_config_parser_fill_opts(config,
                                         UCC_CONFIG_GET_TABLE(ucc_context_config_table),
                                         lib->full_prefix, 0);
    if (status != UCC_OK) {
        ucc_error("failed to read UCC core context config");
        goto err_config;
    }

    config->lib     = lib;
    config->cl_cfgs = (ucc_cl_context_config_t **)ucc_calloc(
        lib->n_cl_libs_opened, sizeof(ucc_cl_context_config_t *),
        "cl_configs_array");
    if (config->cl_cfgs == NULL) {
        ucc_error("failed to allocate %zd bytes for cl configs array",
                  sizeof(ucc_cl_context_config_t *));
        status = UCC_ERR_NO_MEMORY;
        goto err_config;
    }

    config->tl_cfgs = (ucc_tl_context_config_t **)ucc_calloc(
        lib->n_tl_libs_opened, sizeof(ucc_tl_context_config_t *),
        "tl_configs_array");
    if (config->tl_cfgs == NULL) {
        ucc_error("failed to allocate %zd bytes for tl configs array",
                  sizeof(ucc_tl_context_config_t *));
        status = UCC_ERR_NO_MEMORY;
        goto err_configs;
    }

    config->n_cl_cfg = 0;
    for (i = 0; i < lib->n_cl_libs_opened; i++) {
        ucc_assert(NULL != lib->cl_libs[i]->iface->cl_context_config.table);
        status =
            ucc_cl_context_config_read(lib->cl_libs[i], config, &cl_config);
        if (UCC_OK != status) {
            ucc_error("failed to read CL \"%s\" context configuration",
                      lib->cl_libs[i]->iface->super.name);
            goto err_cl_config;
        }
        config->cl_cfgs[config->n_cl_cfg] = cl_config;
        config->n_cl_cfg++;
    }

    config->n_tl_cfg = 0;
    for (i = 0; i < lib->n_tl_libs_opened; i++) {
        ucc_assert(NULL != lib->tl_libs[i]->iface->tl_context_config.table);
        status =
            ucc_tl_context_config_read(lib->tl_libs[i], config, &tl_config);
        if (UCC_OK != status) {
            ucc_error("failed to read TL \"%s\" context configuration",
                      lib->tl_libs[i]->iface->super.name);
            goto err_tl_config;
        }
        config->tl_cfgs[config->n_tl_cfg] = tl_config;
        config->n_tl_cfg++;
    }

    *config_p   = config;
    return UCC_OK;

err_tl_config:
    for (i = 0; i < config->n_tl_cfg; i++) {
        ucc_base_config_release(&config->tl_cfgs[i]->super.super);
    }

err_cl_config:
    for (i = 0; i < config->n_cl_cfg; i++) {
        ucc_base_config_release(&config->cl_cfgs[i]->super.super);
    }
    ucc_free(config->tl_cfgs);

err_configs:
    ucc_free(config->cl_cfgs);

err_config:
    ucc_free(config);
    return status;
}

static inline ucc_cl_context_config_t *
find_cl_context_config(ucc_context_config_t *cfg, const char *name)
{
    int i;
    for (i = 0; i < cfg->n_cl_cfg; i++) {
        if (cfg->cl_cfgs[i] &&
            (0 == strcmp(cfg->cl_cfgs[i]->cl_lib->iface->super.name,
                         name))) {
            return cfg->cl_cfgs[i];
        }
    }
    return NULL;
}

static inline ucc_tl_context_config_t *
find_tl_context_config(ucc_context_config_t *cfg, const char *name)
{
    int i;
    for (i = 0; i < cfg->n_tl_cfg; i++) {
        if (cfg->tl_cfgs[i] &&
            (0 == strcmp(cfg->tl_cfgs[i]->tl_lib->iface->super.name,
                         name))) {
            return cfg->tl_cfgs[i];
        }
    }
    return NULL;
}

/* Modifies the ucc_context configuration.
   If user sets cls="all" then this means that the parameter  "name" should
   be modified in ALL available CLS. In this case we loop over all of them,
   and if error is reported by any CL we bail and report error to the user.

   If user passes a comma separated list of CLs, then we go over the list
   and apply modifications to the specified CLs only. */
ucc_status_t ucc_context_config_modify(ucc_context_config_t *config,
                                       const char *components,
                                       const char *name,
                                       const char *value)
{
    int                      i;
    ucc_status_t             status;
    ucc_cl_context_config_t *cl_cfg;
    ucc_tl_context_config_t *tl_cfg;
    char                   **tokens;
    const char              *component;
    unsigned                 n_tokens;

    if (NULL == components) {
        /* cls is NULL means modify core ucc context config */
        status = ucc_config_parser_set_value(config, ucc_context_config_table, name,
                                             value);
        if (UCC_OK != status) {
            ucc_error("failed to modify CORE configuration, name %s, value %s",
                      name, value);;
            return status;
        }
    } else if (0 != strcmp(components, "all")) {
        tokens = ucc_str_split(components, ",");
        if (!tokens) {
            return UCC_ERR_INVALID_PARAM;
        }
        n_tokens = ucc_str_split_count(tokens);

        for (i = 0; i < n_tokens; i++) {
            if (strlen(tokens[i]) < 4) {
                status = UCC_ERR_INVALID_PARAM;
                goto err_input;
            }
            component = tokens[i] + 3;
            if (0 == strncmp(tokens[i], "cl/", 3)) {
                cl_cfg = find_cl_context_config(config, component);
                if (!cl_cfg) {
                    ucc_info("required CL %s is not part of the context",
                             component);
                    status = UCC_ERR_NOT_FOUND;
                    goto err;
                }
                status = ucc_config_parser_set_value(
                    cl_cfg, cl_cfg->cl_lib->iface->cl_context_config.table, name,
                    value);
                if (UCC_OK != status) {
                    ucc_error("failed to modify CL \"%s\" configuration, name %s, "
                              "value %s", component, name, value);
                    goto err;
                }
            } else if (0 == strncmp(tokens[i], "tl/", 3)) {
                tl_cfg = find_tl_context_config(config, component);
                if (!tl_cfg) {
                    ucc_info("required TL %s is not part of the context",
                             component);
                    status = UCC_ERR_NOT_FOUND;
                    goto err;
                }
                status = ucc_config_parser_set_value(
                    tl_cfg, tl_cfg->tl_lib->iface->tl_context_config.table, name,
                    value);
                if (UCC_OK != status) {
                    ucc_error("failed to modify TL \"%s\" configuration, name %s, "
                              "value %s", component, name, value);
                    goto err;
                }
            } else {
                status = UCC_ERR_INVALID_PARAM;
                ucc_error("invalid component name %s", tokens[i]);
                goto err_input;
            }
        }
        ucc_str_split_free(tokens);
    } else {
        for (i = 0; i < config->n_cl_cfg; i++) {
            if (config->cl_cfgs[i]) {
                status = ucc_config_parser_set_value(
                    config->cl_cfgs[i],
                    config->cl_cfgs[i]->cl_lib->iface->cl_context_config.table,
                    name, value);
                if (UCC_OK != status) {
                    ucc_error("failed to modify CL \"%s\" configuration, name "
                              "%s, value %s",
                              config->cl_cfgs[i]->cl_lib->iface->super.name, name,
                              value);
                    return status;
                }
            }
        }
    }
    return UCC_OK;

err_input:
    ucc_error("incorrect component name %s is provided. "
              "expected cl/<cl_name> or tl/<tl_name>.",
              tokens[i]);
err:
    ucc_str_split_free(tokens);
    return status;
}

void ucc_context_config_release(ucc_context_config_t *config)
{
    int i;

    for (i = 0; i < config->n_tl_cfg; i++) {
        ucc_base_config_release(&config->tl_cfgs[i]->super.super);
    }

    for (i = 0; i < config->n_cl_cfg; i++) {
        ucc_base_config_release(&config->cl_cfgs[i]->super.super);
    }

    ucc_config_parser_release_opts(config, ucc_context_config_table);
    ucc_free(config->tl_cfgs);
    ucc_free(config->cl_cfgs);
    ucc_free(config);
}

/* The function prints the configuration of UCC context.
   The ucc_context is a combination of contexts of different
   (potentially multiple) CLs.

   If HEADER flag is required - print it once passing user "title"
   variable. For other cl_contexts use CL name as title so that
   the printed output was clear for a user */
void ucc_context_config_print(const ucc_context_config_h config, FILE *stream,
                              const char *title,
                              ucc_config_print_flags_t print_flags)
{
    int i;
    int print_header = print_flags & UCC_CONFIG_PRINT_HEADER;
    int flags        = print_flags;
    /* cl_context_configs will always be printed with HEADER using
       CL name as title */
    flags |= UCC_CONFIG_PRINT_HEADER;

    if (print_header) {
        ucc_config_parser_print_opts(
            stream, title, config,
            ucc_context_config_table, "",
            config->lib->full_prefix, UCC_CONFIG_PRINT_HEADER);
    }

    ucc_config_parser_print_opts(
        stream, "CORE",
        config, ucc_context_config_table, "",
        config->lib->full_prefix, (ucc_config_print_flags_t)flags);

    for (i = 0; i < config->n_cl_cfg; i++) {
        ucc_config_parser_print_opts(
            stream, config->lib->cl_libs[i]->iface->cl_context_config.name,
            config->cl_cfgs[i],
            config->lib->cl_libs[i]->iface->cl_context_config.table,
            config->lib->cl_libs[i]->iface->cl_context_config.prefix,
            config->lib->full_prefix, (ucc_config_print_flags_t)flags);
    }
}

static inline void ucc_copy_context_params(ucc_context_params_t *dst,
                                           const ucc_context_params_t *src)
{
    dst->mask = src->mask;
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_CONTEXT_PARAM_FIELD_TYPE, type);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_CONTEXT_PARAM_FIELD_OOB, oob);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_CONTEXT_PARAM_FIELD_ID, ctx_id);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_CONTEXT_PARAM_FIELD_SYNC_TYPE,
                            sync_type);
    UCC_COPY_PARAM_BY_FIELD(dst, src, UCC_CONTEXT_PARAM_FIELD_MEM_PARAMS, mem_params);
}

static ucc_status_t ucc_create_tl_contexts(ucc_context_t *ctx,
                                           ucc_context_config_t *ctx_config,
                                           ucc_base_context_params_t b_params)
{
    ucc_lib_info_t     *lib = ctx->lib;
    ucc_tl_lib_t       *tl_lib;
    ucc_base_context_t *b_ctx;
    int                 i, num_tls;
    ucc_status_t        status;
    ucc_base_lib_attr_t attr;
    int                 ctx_service_team;

    ctx_service_team = ctx_config->internal_oob &&
        b_params.params.mask & UCC_CONTEXT_PARAM_FIELD_OOB;
    num_tls = ctx_config->n_tl_cfg;
    ctx->tl_ctx = (ucc_tl_context_t **)ucc_malloc(
        sizeof(ucc_tl_context_t *) * num_tls, "tl_ctx_array");
    if (!ctx->tl_ctx) {
        ucc_error("failed to allocate %zd bytes for tl_ctx array",
                  sizeof(ucc_tl_context_t *) * num_tls);
        return UCC_ERR_NO_MEMORY;
    }
    ctx->n_tl_ctx = 0;
    for (i = 0; i < num_tls; i++) {
        tl_lib = ctx_config->tl_cfgs[i]->tl_lib;
        status = tl_lib->iface->lib.get_attr(&tl_lib->super, &attr);
        if (UCC_OK != status) {
            ucc_error("failed to query tl lib %s attr",
                       tl_lib->iface->super.name);
            return status;
        }
        if ((attr.flags & UCC_BASE_LIB_FLAG_CTX_SERVICE_TEAM_REQUIRED) &&
            (!ctx_service_team)) {
            ucc_debug("can not create tl/%s context because context service "
                      "team is not available for it",
                      tl_lib->iface->super.name);
            continue;
        }
        // coverity[overrun-buffer-val:FALSE]
        status = tl_lib->iface->context.create(
            &b_params, &ctx_config->tl_cfgs[i]->super.super, &b_ctx);
        if (UCC_OK != status) {
            /* UCC_ERR_LAST means component was disabled via TUNE param:
               don't print warning. */
            if (UCC_ERR_LAST != status) {
                if (0 == strcmp(tl_lib->iface->super.name,
                                UCC_CONTEXT_SERVICE_TL)) {
                    ctx->service_tl_failed = 1;
                }
                if (ucc_tl_is_required(lib, tl_lib->iface, 1)) {
                    ucc_error("failed to create tl context for %s",
                              tl_lib->iface->super.name);
                } else {
                    ucc_debug("failed to create tl context for %s",
                              tl_lib->iface->super.name);
                }
            }
            continue;
        }
        ctx->tl_ctx[ctx->n_tl_ctx] = ucc_derived_of(b_ctx, ucc_tl_context_t);
        ctx->n_tl_ctx++;
    }
    if (ctx->n_tl_ctx == 0) {
        ucc_error("no tl contexts were created");
        status = UCC_ERR_NOT_FOUND;
        goto err;
    }
    /* build the list of names of all available tl contexts.
       This is a convenience data struct for CLs */
    ctx->all_tls.count = ctx->n_tl_ctx;
    ctx->all_tls.names = ucc_malloc(sizeof(char*) * ctx->n_tl_ctx, "all_tls");
    if (!ctx->all_tls.names) {
        ucc_error("failed to allocate %zd bytes for all_tls names",
                  sizeof(char*) * ctx->n_tl_ctx);
        status = UCC_ERR_NO_MEMORY;
        goto err;

    }
    for (i = 0; i < ctx->n_tl_ctx; i++) {
        ctx->all_tls.names[i] = (char*)ucc_derived_of(ctx->tl_ctx[i]->super.lib,
                                               ucc_tl_lib_t)->iface->super.name;
    }
    return UCC_OK;
err:
    for (i = 0; i < ctx->n_tl_ctx; i++) {
        tl_lib = ucc_derived_of(ctx->tl_ctx[i]->super.lib, ucc_tl_lib_t);
        tl_lib->iface->context.destroy(&ctx->tl_ctx[i]->super);
    }
    ucc_free(ctx->tl_ctx);
    ctx->tl_ctx   = NULL;
    ctx->n_tl_ctx = 0;
    return status;
}

ucc_status_t ucc_core_addr_exchange(
    ucc_context_t *context, ucc_oob_coll_t *oob,
    ucc_addr_storage_t *addr_storage)
{
    size_t             *addr_lens;
    ucc_context_attr_t  attr;
    ucc_status_t        status;
    ucc_rank_t          i;
    size_t              max_addrlen;

poll:
    if (addr_storage->oob_req) {
        status = oob->req_test(addr_storage->oob_req);
        if (status < 0) {
            oob->req_free(addr_storage->oob_req);
            ucc_error("oob req test failed during team addr exchange");
            return status;
        } else if (UCC_INPROGRESS == status) {
            return status;
        }
        oob->req_free(addr_storage->oob_req);
        addr_storage->oob_req = NULL;
    }

    if (0 == addr_storage->addr_len) {
        if (NULL == addr_storage->storage) {
            addr_storage->size = oob->n_oob_eps;
            attr.mask          = UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN |
                                 UCC_CONTEXT_ATTR_FIELD_CTX_ADDR;
            status = ucc_context_get_attr(context, &attr);
            if (UCC_OK != status) {
                ucc_error("failed to query ctx address");
                return status;
            }

            addr_storage->storage = ucc_malloc(
                addr_storage->size * sizeof(size_t), "max_addrlen_tmp");
            if (!addr_storage->storage) {
                ucc_error(
                    "failed to allocate %zd bytes for max_addrlen tmp storage",
                    addr_storage->size * sizeof(size_t));
                return UCC_ERR_NO_MEMORY;
            }

            status = oob->allgather(
                &context->attr.ctx_addr_len,
                addr_storage->storage,
                sizeof(size_t),
                oob->coll_info,
                &addr_storage->oob_req);
            if (UCC_OK != status) {
                ucc_error("failed to start oob allgather");
                return status;
            }
            goto poll;
        }
        addr_lens = (size_t *)addr_storage->storage;
        ucc_assert(addr_storage->storage != NULL);
        for (i = 0; i < addr_storage->size; i++) {
            if (addr_lens[i] > addr_storage->addr_len) {
                addr_storage->addr_len = addr_lens[i];
            }
        }

        if (addr_storage->addr_len == 0) {
            ucc_free(addr_storage->storage);
            addr_storage->storage = NULL;
            return UCC_OK;
        }

        max_addrlen           = addr_storage->addr_len;
        addr_storage->storage = ucc_realloc(
            addr_storage->storage,
            (addr_storage->size + 1) * max_addrlen,
            "addr_storage");
        if (!addr_storage->storage) {
            ucc_error(
                "failed to allocate %zd bytes for addr storage",
                addr_storage->size * max_addrlen);
            return UCC_ERR_NO_MEMORY;
        }

        memcpy(
            PTR_OFFSET(addr_storage->storage, max_addrlen * addr_storage->size),
            context->attr.ctx_addr,
            context->attr.ctx_addr_len);
        status = oob->allgather(
            PTR_OFFSET(addr_storage->storage, max_addrlen * addr_storage->size),
            addr_storage->storage,
            max_addrlen,
            oob->coll_info,
            &addr_storage->oob_req);
        if (UCC_OK != status) {
            ucc_error("failed to start oob allgather");
            return status;
        }
        goto poll;
    }
    ucc_assert(addr_storage->addr_len);

    {
        /* Compute storage rank and check proc info uniqeness */
        ucc_rank_t                 r = UCC_RANK_MAX;
        int                        j;
        ucc_context_addr_header_t *h, *h0;

        addr_storage->flags = UCC_ADDR_STORAGE_FLAG_TLS_SYMMETRIC;
        h0                  = UCC_ADDR_STORAGE_RANK_HEADER(addr_storage, 0);
        for (i = 0; i < addr_storage->size; i++) {
            h = UCC_ADDR_STORAGE_RANK_HEADER(addr_storage, i);
            if (UCC_CTX_ID_EQUAL(context->id, h->ctx_id)) {
                /* We should find local id only once. However, due to node hashing
                   there is tiny chance of collision: check it */
                if (r != UCC_RANK_MAX) {
                    ucc_error("proc info collision: %d %d", r, i);
                    return UCC_ERR_NO_MESSAGE;
                }
                r = i;
            }
            if (h->n_components == h0->n_components) {
                /*check if TLs array is the same*/
                for (j = 0; j < h->n_components; j++) {
                    if (h->components[j].id != h0->components[j].id) {
                        addr_storage->flags = 0;
                        break;
                    }
                }
            } else {
                addr_storage->flags = 0;
            }
        }
        addr_storage->rank = r;
    }

    return UCC_OK;
}


ucc_status_t ucc_core_addr_exchange_after_ctx_id(
    ucc_context_t *context, ucc_oob_coll_t *oob, ucc_addr_storage_t *addr_storage)
{
    const size_t ctx_addr_prefix_len =
        offsetof(ucc_context_addr_header_t, n_components);
    ucc_context_attr_t attr;
    ucc_status_t       status;

poll:
    if (addr_storage->oob_req) {
        status = oob->req_test(addr_storage->oob_req);
        if (status < 0) {
            oob->req_free(addr_storage->oob_req);
            ucc_error("oob req test failed during team addr exchange");
            return status;
        } else if (UCC_INPROGRESS == status) {
            return status;
        }
        oob->req_free(addr_storage->oob_req);
        addr_storage->oob_req = NULL;
    }

    if ((addr_storage->flags & UCC_ADDR_STORAGE_FLAG_CTX_ID_PREFIX) &&
        (addr_storage->addr_len == ctx_addr_prefix_len) &&
        (addr_storage->storage != NULL)) {
        if (addr_storage->size != (ucc_rank_t)oob->n_oob_eps) {
            ucc_error("addr_storage size %d does not match OOB eps %u",
                      addr_storage->size, oob->n_oob_eps);
            return UCC_ERR_INVALID_PARAM;
        }
        attr.mask = UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN |
                    UCC_CONTEXT_ATTR_FIELD_CTX_ADDR;
        status    = ucc_context_get_attr(context, &attr);
        if (UCC_OK != status) {
            ucc_error("failed to query ctx address");
            return status;
        }
        ucc_free(addr_storage->storage);
        addr_storage->storage = ucc_malloc(
            addr_storage->size * sizeof(size_t), "max_addrlen_tmp");
        if (!addr_storage->storage) {
            ucc_error(
                "failed to allocate %zd bytes for max_addrlen tmp storage",
                addr_storage->size * sizeof(size_t));
            return UCC_ERR_NO_MEMORY;
        }
        addr_storage->addr_len = 0;
        addr_storage->flags &= ~UCC_ADDR_STORAGE_FLAG_CTX_ID_PREFIX;

        status = oob->allgather(
            &context->attr.ctx_addr_len, addr_storage->storage, sizeof(size_t),
            oob->coll_info, &addr_storage->oob_req);
        if (UCC_OK != status) {
            ucc_error("failed to start oob allgather");
            return status;
        }
        goto poll;
    }

    return ucc_core_addr_exchange(context, oob, addr_storage);
}

ucc_status_t ucc_core_ctx_id_exchange(ucc_context_t *context, ucc_oob_coll_t *oob,
                                      ucc_addr_storage_t *addr_storage)
{
    /* Caller must pass addr_storage cleared for a new exchange: at entry,
       addr_len == 0 iff storage == NULL. */
    const size_t ctx_addr_prefix_len = sizeof(ucc_context_id_t) +
                                     sizeof(ucc_host_info_t);
    ucc_status_t               status;
    ucc_rank_t                 i;
    ucc_context_addr_header_t *h;
    void                      *scratch;
    ucc_rank_t                 r;

poll:
    if (addr_storage->oob_req) {
        status = oob->req_test(addr_storage->oob_req);
        if (status < 0) {
            oob->req_free(addr_storage->oob_req);
            addr_storage->oob_req = NULL;
            ucc_free(addr_storage->storage);
            addr_storage->storage = NULL;
            addr_storage->addr_len = 0;
            ucc_error("oob req test failed during ctx id prefix exchange");
            return status;
        } else if (UCC_INPROGRESS == status) {
            return status;
        }
        oob->req_free(addr_storage->oob_req);
        addr_storage->oob_req = NULL;
    }
    if (0 == addr_storage->addr_len) {
        /* addr_len == 0 iff storage == NULL at entry / before prefix allgather. */
        ucc_assert(NULL == addr_storage->storage);
        addr_storage->size = oob->n_oob_eps;

        addr_storage->storage = ucc_malloc(
            (addr_storage->size + 1) * ctx_addr_prefix_len, "ctx_ids_storage");
        if (!addr_storage->storage) {
            ucc_error(
                "failed to allocate %zd bytes for ctx_ids storage",
                (addr_storage->size + 1) * ctx_addr_prefix_len);
            return UCC_ERR_NO_MEMORY;
        }
        addr_storage->addr_len = ctx_addr_prefix_len;

        scratch = PTR_OFFSET(addr_storage->storage,
                             ctx_addr_prefix_len * addr_storage->size);
        memset(scratch, 0, ctx_addr_prefix_len);
        h                         = (ucc_context_addr_header_t *)scratch;
        h->ctx_id                 = context->id;
        h->host_info              = ucc_local_host;

        status = oob->allgather(scratch, addr_storage->storage,
                                ctx_addr_prefix_len, oob->coll_info,
                                &addr_storage->oob_req);
        if (UCC_OK != status) {
            ucc_free(addr_storage->storage);
            addr_storage->storage = NULL;
            addr_storage->addr_len = 0;
            ucc_error("failed to start oob allgather for ctx_ids");
            return status;
        }
        goto poll;
    }
    /* addr_len is the per-rank prefix stride; set with storage when the prefix
       allgather is started (see allocation block above). */
    {
        r = UCC_RANK_MAX;

        for (i = 0; i < addr_storage->size; i++) {
            h = (ucc_context_addr_header_t *)PTR_OFFSET(
                addr_storage->storage, addr_storage->addr_len * i);
            if (UCC_CTX_ID_EQUAL(context->id, h->ctx_id)) {
                if (r != UCC_RANK_MAX) {
                    ucc_error("ctx_id collision: %d %d", r, i);
                    ucc_free(addr_storage->storage);
                    addr_storage->storage = NULL;
                    addr_storage->addr_len = 0;
                    return UCC_ERR_NO_MESSAGE;
                }
                r = i;
            }
        }

        addr_storage->flags = UCC_ADDR_STORAGE_FLAG_CTX_ID_PREFIX;
        addr_storage->rank  = r;

    }
    return UCC_OK;
}

static void remove_tl_ctx_from_array(ucc_tl_context_t **array, unsigned *size,
                                     ucc_tl_context_t *tl_ctx)
{
    int i;

    for (i = 0; i < (*size); i++) {
        if (array[i] == tl_ctx) {
            break;
        }
    }
    if (i == (*size)) {
        /* given tl_ctx is not part of array */
        return;
    }
    /* decrement array size and do cyclic shift */
    (*size)--;
    for (; i < (*size); i++) {
        array[i] = array[i + 1];
    }
}

static ucc_status_t ucc_context_create_service_team(
    const ucc_context_params_t *params, ucc_context_t *ctx)
{
    ucc_status_t           status;
    ucc_status_t           destroy_status;
    ucc_base_team_params_t t_params;
    ucc_base_team_t       *b_team;

    if (!(params->mask & UCC_CONTEXT_PARAM_FIELD_OOB)) {
        ucc_debug("service team cannot be created without context oob");
        return UCC_ERR_NOT_SUPPORTED;
    }

    if (params->oob.n_oob_eps <= 1) {
        ucc_debug("service team cannot be created for communicator of size 1");
        return UCC_ERR_NOT_SUPPORTED;
    }

    status = ucc_tl_context_get(ctx, UCC_CONTEXT_SERVICE_TL, &ctx->service_ctx);
    if (status != UCC_OK) {
        ucc_debug(
            "service team cannot be created, TL UCP context is not available");
        /* Absent by configuration is uniform across ranks, a failure is not */
        return ctx->service_tl_failed ? status : UCC_ERR_NOT_SUPPORTED;
    }

    memset(&t_params.map, 0, sizeof(ucc_ep_map_t));
    memset(&t_params.params, 0, sizeof(ucc_team_params_t));

    t_params.params.mask = UCC_TEAM_PARAM_FIELD_EP |
                           UCC_TEAM_PARAM_FIELD_EP_RANGE |
                           UCC_TEAM_PARAM_FIELD_OOB;
    t_params.params.oob.allgather = ctx->params.oob.allgather;
    t_params.params.oob.req_test  = ctx->params.oob.req_test;
    t_params.params.oob.req_free  = ctx->params.oob.req_free;
    t_params.params.oob.coll_info = ctx->params.oob.coll_info;
    t_params.params.oob.n_oob_eps = ctx->params.oob.n_oob_eps;
    t_params.params.ep_range      = UCC_COLLECTIVE_EP_RANGE_CONTIG;
    t_params.params.ep            = ctx->rank;
    t_params.rank                 = ctx->rank;
    t_params.size                 = ctx->params.oob.n_oob_eps;
    /* CORE scope id - never overlaps with CL type */
    t_params.scope                = UCC_CL_LAST + 1;
    t_params.scope_id             = 0;
    t_params.id                   = 0;
    t_params.team                 = NULL;
    t_params.map.type             = UCC_EP_MAP_FULL;
    t_params.map.ep_num           = t_params.size;
    status                        = UCC_TL_CTX_IFACE(ctx->service_ctx)
                 ->team.create_post(
                     &ctx->service_ctx->super, &t_params, &b_team);
    if (UCC_OK != status) {
        ucc_debug(
            "context service team create post failed with status: %s",
            ucc_status_string(status));
        goto exit_err;
    }
    do {
        status = UCC_TL_CTX_IFACE(ctx->service_ctx)->team.create_test(b_team);
    } while (UCC_INPROGRESS == status);

    if (status < 0) {
        ucc_debug(
            "failed to create context service team with status: %s",
            ucc_status_string(status));
        while (UCC_INPROGRESS ==
               (destroy_status =
                    UCC_TL_CTX_IFACE(ctx->service_ctx)->team.destroy(b_team))) {
        }
        if (destroy_status < 0) {
            ucc_debug("failed to destroy context service team after create "
                      "failure with status: %s",
                      ucc_status_string(destroy_status));
        }
        goto exit_err;
    }
    ctx->service_team = ucc_derived_of(b_team, ucc_tl_team_t);

    return UCC_OK;

exit_err:
    ucc_tl_context_put(ctx->service_ctx);
    ctx->service_ctx  = NULL;
    ctx->service_team = NULL;
    return status;
}

/* Create the team cache of @ctx; its cookie seed is set with ctx->id */
static ucc_status_t ucc_context_team_cache_init(
    ucc_context_t *ctx, const ucc_context_config_t *config)
{
    /* Every pool word holds 64 ids; id 0 is reserved */
    uint64_t pool_ids  = (uint64_t)config->team_ids_pool_size * 64;
    uint64_t reserved  = (uint64_t)UCC_TEAM_CACHE_ID_HEADROOM + 1;
    uint32_t safe_max  = (pool_ids > reserved)
                             ? (uint32_t)(pool_ids - reserved) : 0;
    uint32_t cache_max = config->team_cache_max_size;
    ucc_team_cache_eviction_policy_t eviction;
    ucc_status_t                     status;

    /* Retained teams hold team ids, so bound the cache by the id pool */
    if (cache_max > safe_max) {
        ucc_info("team cache: UCC_TEAM_CACHE_MAX_SIZE=%u clamped to %u by "
                 "UCC_TEAM_IDS_POOL_SIZE=%u", cache_max, safe_max,
                 config->team_ids_pool_size);
        cache_max = safe_max;
    }

    eviction = (ucc_team_cache_eviction_policy_t)config->team_cache_eviction;
    if (!config->team_cache_agreement) {
        /* Ranks evict and re-seat at different times, only a vote aligns */
        if (config->team_cache_reseat) {
            ucc_warn("team cache: UCC_TEAM_CACHE_RESEAT=y is ignored with "
                     "UCC_TEAM_CACHE_AGREEMENT=n");
        }
        ucc_debug("team cache: no eviction with UCC_TEAM_CACHE_AGREEMENT=n");
        eviction = UCC_TEAM_CACHE_EVICTION_NONE;
    }
    status = ucc_team_cache_init(&ctx->team_cache, cache_max, eviction,
                                 config->team_cache_disable_linear_check);
    if (UCC_OK != status) {
        /* Fatal, not degraded: a cache-less rank would skip the vote its
           peers wait on, so only configuration may decide caching */
        ucc_error("failed to init team cache: %s", ucc_status_string(status));
        return status;
    }
    ctx->team_cache->dump_stats = config->team_cache_dump_stats;
    ctx->team_cache->derived    = config->team_cache_derived;
    ctx->team_cache->reseat     = config->team_cache_reseat &&
                                  config->team_cache_agreement;
    ctx->team_cache->agreement  = config->team_cache_agreement;
    ucc_debug("team cache enabled (max_size=%u)", cache_max);
    return UCC_OK;
}

ucc_status_t ucc_context_create_proc_info(
    ucc_lib_h lib, const ucc_context_params_t *params,
    const ucc_context_config_h config, ucc_context_h *context,
    ucc_proc_info_t *proc_info)
{
    uint32_t                  topo_required                = 0;
    uint64_t                  created_ctx_counter          = 0;
    int                       ctx_prefix_for_addr_exchange = 0;
    ucc_topo_t               *topo                         = NULL;
    ucc_base_context_params_t b_params;
    ucc_base_context_t       *b_ctx;
    ucc_base_ctx_attr_t       c_attr;
    ucc_cl_lib_attr_t         l_attr;
    ucc_cl_lib_t             *cl_lib;
    ucc_tl_context_t         *tl_ctx;
    ucc_tl_lib_t             *tl_lib;
    ucc_context_t            *ctx;
    ucc_status_t              status;
    ucc_subset_t              set;
    ucc_rank_t                node_local_rank;
    uint64_t                  i, j, n_tl_ctx;
    int                       num_cls;

    num_cls = config->n_cl_cfg;
    ctx     = ucc_calloc(1, sizeof(ucc_context_t), "ucc_context");
    if (!ctx) {
        ucc_error("failed to allocate %zd bytes for ucc_context",
                  sizeof(ucc_context_t));
        status = UCC_ERR_NO_MEMORY;
        goto error;
    }
    ctx->net_devices.count = 0;
    ucc_config_names_array_dup(&ctx->net_devices, &config->net_devices);

    ctx->throttle_progress = config->throttle_progress;
    ctx->rank              = UCC_RANK_MAX;
    ctx->lib               = lib;
    ctx->ids.pool_size     = config->team_ids_pool_size;
    ucc_spinlock_init(&ctx->ids.lock, 0);
    if (config->team_cache_enable) {
        status = ucc_context_team_cache_init(ctx, config);
        if (UCC_OK != status) {
            goto error_ctx;
        }
    }
    ucc_list_head_init(&ctx->progress_list);
    ucc_copy_context_params(&ctx->params, params);
    ucc_copy_context_params(&b_params.params, params);
    b_params.context           = ctx;
    b_params.estimated_num_eps = config->estimated_num_eps;
    b_params.estimated_num_ppn = config->estimated_num_ppn;
    b_params.node_local_id     = (config->node_local_id == UCC_ULUNITS_TOPO)
                                     ? UCC_ULUNITS_AUTO
                                     : config->node_local_id;
    b_params.prefix            = lib->full_prefix;
    b_params.thread_mode       = lib->attr.thread_mode;
    if (params->mask & UCC_CONTEXT_PARAM_FIELD_OOB) {
        ctx->rank = params->oob.oob_ep;
#ifdef ENABLE_DEBUG
        ucc_check_wait_for_debugger(ctx->rank);
#endif
    }

    ctx->id.pi      = *proc_info;
    ctx->id.seq_num = ucc_atomic_fadd32(&ucc_context_seq_num, 1);

    if (config->node_local_id == UCC_ULUNITS_TOPO) {
        if ((params->mask & UCC_CONTEXT_PARAM_FIELD_OOB) &&
            params->oob.n_oob_eps == 1) {
            b_params.node_local_id = 0;
        } else if ((params->mask & UCC_CONTEXT_PARAM_FIELD_OOB) &&
                   params->oob.n_oob_eps > 1) {
            status = ucc_sysinfo_get_host_info(&ucc_local_host);
            if (UCC_OK != status) {
                ucc_error("failed to refresh host info for ctx topo exchange");
                goto error_ctx_create;
            }
            do {
                /* UCC context create is blocking fn, so we can wait here for the
                completion of addr exchange */
                status = ucc_core_ctx_id_exchange(ctx, &ctx->params.oob,
                                                &ctx->addr_storage);
                if (status < 0) {
                    ucc_error("failed to exchange addresses during context "
                            "creation with status: %s",
                            ucc_status_string(status));
                    goto error_ctx_create;
                }
            } while (status == UCC_INPROGRESS);
            if (ctx->addr_storage.rank == UCC_RANK_MAX) {
                ucc_error("ctx_id not found in exchanged ids, rank detection "
                          "failed");
                status = UCC_ERR_NO_MESSAGE;
                ucc_free(ctx->addr_storage.storage);
                ctx->addr_storage.storage = NULL;
                ctx->addr_storage.addr_len = 0;
                goto error_ctx_create;
            }
            if (ctx->addr_storage.rank != params->oob.oob_ep) {
                ucc_error("ctx_id exchange rank %d does not match OOB ep %d",
                          ctx->addr_storage.rank, params->oob.oob_ep);
                status = UCC_ERR_NO_MESSAGE;
                ucc_free(ctx->addr_storage.storage);
                ctx->addr_storage.storage = NULL;
                ctx->addr_storage.addr_len = 0;
                goto error_ctx_create;
            }
            status = ucc_context_topo_init(&ctx->addr_storage, &ctx->topo);
            if (UCC_OK != status) {
                ucc_free(ctx->addr_storage.storage);
                ctx->addr_storage.storage = NULL;
                ctx->addr_storage.addr_len = 0;
                ucc_error("failed to init ctx topo");
                goto error_ctx_create;
            }
            ucc_assert(ctx->topo != NULL);

            memset(&set.map, 0, sizeof(ucc_ep_map_t));
            set.map.type   = UCC_EP_MAP_FULL;
            set.myrank     = params->oob.oob_ep;
            set.map.ep_num = params->oob.n_oob_eps;

            status = ucc_topo_init(set, ctx->topo, &topo);
            if (UCC_OK != status) {
                ucc_error("failed to init topo for computing local rank");
                ucc_free(ctx->addr_storage.storage);
                ctx->addr_storage.storage = NULL;
                ctx->addr_storage.addr_len = 0;
                goto error_ctx_create;
            }
            node_local_rank = ucc_topo_node_local_rank(topo);
            if (node_local_rank == UCC_RANK_INVALID) {
                node_local_rank = 0;
            }
            b_params.node_local_id = node_local_rank;
            ucc_topo_cleanup(topo);

            ctx_prefix_for_addr_exchange = 1;
            ucc_context_topo_cleanup(ctx->topo);
            ctx->topo = NULL;
        }
    }

    status = ucc_create_tl_contexts(ctx, config, b_params);
    if (UCC_OK != status) {
        /* only critical error could have happened - bail */
        ucc_error("failed to create tl contexts");
        goto error_ctx;
    }

    ctx->cl_ctx = (ucc_cl_context_t **)ucc_malloc(
        sizeof(ucc_cl_context_t *) * num_cls, "cl_ctx_array");
    if (!ctx->cl_ctx) {
        ucc_error("failed to allocate %zd bytes for cl_ctx array",
                  sizeof(ucc_cl_context_t *) * num_cls);
        status = UCC_ERR_NO_MEMORY;
        goto error_ctx;
    }
    ctx->n_cl_ctx = 0;
    ctx->cl_flags = 0;
    for (i = 0; i < num_cls; i++) {
        cl_lib = config->cl_cfgs[i]->cl_lib;
        // coverity[overrun-buffer-val:FALSE]
        status = cl_lib->iface->context.create(
            &b_params, &config->cl_cfgs[i]->super.super, &b_ctx);
        if (UCC_OK != status) {
            if (lib->specific_cls_requested) {
                ucc_error("failed to create cl context for %s",
                          cl_lib->iface->super.name);
                goto error_ctx_create;
            } else {
                /* UCC_ERR_LAST means component was disabled via TUNE param:
                   don't print warning. */
                if (UCC_ERR_LAST != status) {

                    ucc_warn("failed to create cl context for %s, skipping",
                             cl_lib->iface->super.name);
                }
                continue;
            }
        }
        ctx->cl_ctx[ctx->n_cl_ctx] = ucc_derived_of(b_ctx, ucc_cl_context_t);
        ctx->n_cl_ctx++;

        memset(&c_attr, 0, sizeof(c_attr));
        status = cl_lib->iface->context.get_attr(b_ctx, &c_attr);
        if (status != UCC_OK) {
            ucc_error("failed to query context attributes for %s",
                      cl_lib->iface->super.name);
            goto error_ctx_create;
        }
        if (c_attr.topo_required) {
            topo_required = 1;
        }

        memset(&l_attr, 0, sizeof(l_attr));
        status = cl_lib->iface->lib.get_attr(&cl_lib->super, &l_attr.super);
        if (UCC_OK != status) {
            ucc_error("failed to query lib %s attr", cl_lib->iface->super.name);
            goto error_ctx_create;
        }
        ctx->cl_flags |= l_attr.super.flags;
    }
    if (0 == ctx->n_cl_ctx) {
        ucc_error("no CL context created in ucc_context_create");
        status = UCC_ERR_NO_MESSAGE;
        goto error_ctx_create;
    }

    /* Initialize ctx thread mode:
       if context is EXCLUSIVE then thread_mode is always SINGLE,
       otherwise it is  inherited from lib */
    ctx->thread_mode = ((params->type == UCC_CONTEXT_EXCLUSIVE) &&
                        (params->mask & UCC_CONTEXT_PARAM_FIELD_TYPE))
                           ? UCC_THREAD_SINGLE
                           : lib->attr.thread_mode;
    status           = ucc_progress_queue_init(&ctx->pq, ctx->thread_mode,
                                               config->lock_free_progress_q);
    if (UCC_OK != status) {
        ucc_error("failed to init progress queue for context %p", ctx);
        goto error_ctx_create;
    }
    if (ctx->team_cache != NULL) {
        /* Instance cookies carry the context seq_num in their high half */
        ctx->team_cache->cache_gen = (uint64_t)ctx->id.seq_num << 32;
    }
    if (params->mask & UCC_CONTEXT_PARAM_FIELD_OOB &&
        params->oob.n_oob_eps > 1) {
        do {
            /* UCC context create is blocking fn, so we can wait here for the
               completion of addr exchange */
            if (ctx_prefix_for_addr_exchange) {
                status = ucc_core_addr_exchange_after_ctx_id(
                    ctx, &ctx->params.oob, &ctx->addr_storage);
            } else {
                status = ucc_core_addr_exchange(ctx, &ctx->params.oob,
                                                &ctx->addr_storage);
            }
            if (status < 0) {
                ucc_error("failed to exchange addresses during context "
                          "creation with status: %s",
                          ucc_status_string(status));
                goto error_ctx_create;
            }
        } while (status == UCC_INPROGRESS);

        if (topo_required && !ctx->topo) {
            /* At least one available CL context reported it needs topo info */
            status = ucc_context_topo_init(&ctx->addr_storage, &ctx->topo);
            if (UCC_OK != status) {
                ucc_error("failed to init ctx topo");
                ucc_free(ctx->addr_storage.storage);
                ctx->addr_storage.storage = NULL;
                ctx->addr_storage.addr_len = 0;
                goto error_ctx_create;
            }
        }
        if (ctx->addr_storage.rank == UCC_RANK_MAX) {
            ucc_error("ctx_id not found after address exchange, rank detection "
                      "failed");
            status = UCC_ERR_NO_MESSAGE;
            goto error_ctx_create;
        }
        ucc_assert(ctx->addr_storage.rank == params->oob.oob_ep);
    }

    if (config->internal_oob) {
        status = ucc_context_create_service_team(params, ctx);
        if (status != UCC_OK) {
            if (config->internal_oob == 2) {
                ucc_error(
                    "UCC_INTERNAL_OOB was force requested but "
                    "service team cannot be created");
                goto error_ctx_create;
            } else if (status != UCC_ERR_NOT_SUPPORTED &&
                       ctx->team_cache != NULL && ctx->team_cache->agreement) {
                /* A rank that lost it alone would skip the vote */
                ucc_error("team cache: no context service team for the "
                          "agreement vote: %s", ucc_status_string(status));
                goto error_ctx_create;
            } else {
                ucc_debug("context service team cannot be created");
            }
        }
    }

    /* No service team by configuration (a runtime failure is fatal above):
       the vote cannot run, so drop the cache, identically on every rank */
    if (ctx->team_cache != NULL && ctx->team_cache->agreement &&
        ctx->service_team == NULL) {
        if ((params->mask & UCC_CONTEXT_PARAM_FIELD_OOB) &&
            params->oob.n_oob_eps > 1 && ctx->rank == 0) {
            ucc_warn("team cache disabled: the agreement vote needs a "
                     "context service team");
        } else {
            ucc_debug("team cache disabled: no context service team");
        }
        ucc_team_cache_destroy(ctx->team_cache);
        ctx->team_cache = NULL;
    }
    if (ctx->team_cache != NULL) {
        /* Registered only once the cache is final for this context */
        status = ucc_context_progress_register(
            ctx, ucc_team_cache_progress_cb, ctx->team_cache);
        if (UCC_OK != status) {
            ucc_error("failed to register team cache progress: %s",
                      ucc_status_string(status));
            goto error_ctx_create;
        }
    }

    n_tl_ctx = ctx->n_tl_ctx;
    for (i = 0; i < n_tl_ctx; i++) {
        tl_ctx = ctx->tl_ctx[i];
        tl_lib = ucc_derived_of(tl_ctx->super.lib, ucc_tl_lib_t);
        if (tl_lib->iface->context.create_epilog) {
            status = tl_lib->iface->context.create_epilog(&tl_ctx->super);
            if (UCC_OK == status) {
                created_ctx_counter++;
            } else {
                if (ucc_tl_is_required(lib, tl_lib->iface, 1)) {
                    ucc_error("ctx create epilog for %s failed with status: %s",
                              tl_lib->iface->super.name, ucc_status_string(status));
                    goto error_ctx_create;
                } else {
                    ucc_debug("ctx create epilog for %s failed with status: %s",
                              tl_lib->iface->super.name, ucc_status_string(status));
                    tl_lib->iface->context.destroy(&tl_ctx->super);
                    for (j = 0; j < ctx->n_cl_ctx; j++) {
                        remove_tl_ctx_from_array(ctx->cl_ctx[j]->tl_ctxs,
                                                 &ctx->cl_ctx[j]->n_tl_ctxs,
                                                 tl_ctx);
                    }
                    remove_tl_ctx_from_array(ctx->tl_ctx, &ctx->n_tl_ctx,
                                             tl_ctx);
                }
            }
        } else {
            created_ctx_counter++;
        }
    }
    if (0 == created_ctx_counter) {
        ucc_error("no TL context created");
        status = UCC_ERR_NO_RESOURCE;
        goto error_ctx_create;
    }

    ucc_debug("created ucc context %p for lib %s: type %s, thread mode %s, oob %s, num eps %d, num ppn %d",
              ctx, lib->full_prefix,
              params->mask & UCC_CONTEXT_PARAM_FIELD_TYPE ? ucc_context_type_str(params->type) : "n/a",
              ucc_thread_mode_str(ctx->thread_mode),
              params->mask & UCC_CONTEXT_PARAM_FIELD_OOB ? "true" : "false",
              config->estimated_num_eps,
              config->estimated_num_ppn);
    *context = ctx;
    return UCC_OK;

error_ctx_create:
    for (i = 0; i < ctx->n_cl_ctx; i++) {
        cl_lib = ucc_derived_of(ctx->cl_ctx[i]->super.lib, ucc_cl_lib_t);
        cl_lib->iface->context.destroy(&ctx->cl_ctx[i]->super);
    }
    ucc_free(ctx->cl_ctx);
error_ctx:
    /* No peer runs the matching OOB teardown of a failed create */
    ctx->params.mask &= ~UCC_CONTEXT_PARAM_FIELD_OOB;
    for (i = 0; i < ctx->n_tl_ctx; i++) {
        tl_ctx = ctx->tl_ctx[i];
        if ((ctx->service_team != NULL) && (tl_ctx == ctx->service_ctx)) {
            /* Destroyed last, as in ucc_context_destroy */
            continue;
        }
        tl_lib = ucc_derived_of(tl_ctx->super.lib, ucc_tl_lib_t);
        tl_lib->iface->context.destroy(&tl_ctx->super);
    }
    if (ctx->service_team != NULL) {
        while (UCC_INPROGRESS ==
               UCC_TL_CTX_IFACE(ctx->service_ctx)
                   ->team.destroy(&ctx->service_team->super)) {
            ucc_context_progress(ctx);
        }
        ucc_tl_context_put(ctx->service_ctx);
        tl_lib = ucc_derived_of(ctx->service_ctx->super.lib, ucc_tl_lib_t);
        tl_lib->iface->context.destroy(&ctx->service_ctx->super);
    }
    ucc_free(ctx->tl_ctx);
    ucc_free(ctx->all_tls.names);
    if (ctx->pq != NULL) {
        ucc_progress_queue_finalize(ctx->pq);
    }
    ucc_config_names_array_free(&ctx->net_devices);
    if (ctx->attr.mask & UCC_CONTEXT_ATTR_FIELD_CTX_ADDR) {
        ucc_free(ctx->attr.ctx_addr);
    }
    ucc_context_topo_cleanup(ctx->topo);
    ctx->topo = NULL;
    ucc_free(ctx->addr_storage.storage);
    ctx->addr_storage.storage = NULL;
    if (ctx->team_cache != NULL) {
        ucc_context_progress_deregister(
            ctx, ucc_team_cache_progress_cb, ctx->team_cache);
    }
    ucc_team_cache_destroy(ctx->team_cache); /* NULL-safe */
    ucc_spinlock_destroy(&ctx->ids.lock);
    ucc_free(ctx);
error:
    return status;
}

ucc_status_t ucc_context_create(ucc_lib_h lib,
                                const ucc_context_params_t *params,
                                const ucc_context_config_h  config,
                                ucc_context_h *context)
{
    return ucc_context_create_proc_info(lib, params, config, context,
                                        &ucc_local_proc);
}

static ucc_status_t ucc_context_free_attr(ucc_context_attr_t *context_attr)
{
    if (context_attr->mask & UCC_CONTEXT_ATTR_FIELD_CTX_ADDR) {
        ucc_free(context_attr->ctx_addr);
    }
    return UCC_OK;
}

ucc_status_t ucc_context_destroy(ucc_context_t *context)
{
    ucc_cl_context_t *cl_ctx;
    ucc_cl_lib_t     *cl_lib;
    ucc_tl_context_t *tl_ctx;
    ucc_tl_lib_t     *tl_lib;
    int               i;
    ucc_status_t      status;

    if (UCC_OK != ucc_context_free_attr(&context->attr)) {
        ucc_error("failed to free context attributes");
    }

    /* Retained teams hold CL/TL refs, so drain before those are destroyed */
    if (context->team_cache) {
        if (context->team_cache->dump_stats) {
            ucc_team_cache_dump_stats(context->team_cache);
        }
        ucc_context_progress_deregister(
            context, ucc_team_cache_progress_cb, context->team_cache);
        ucc_team_cache_drain(context);
        ucc_team_cache_destroy(context->team_cache);
        context->team_cache = NULL;
    }
    for (i = 0; i < context->n_cl_ctx; i++) {
        cl_ctx = context->cl_ctx[i];
        cl_lib = ucc_derived_of(cl_ctx->super.lib, ucc_cl_lib_t);
        cl_lib->iface->context.destroy(&cl_ctx->super);
    }
    ucc_free(context->cl_ctx);

    for (i = 0; i < context->n_tl_ctx; i++) {
        tl_ctx = context->tl_ctx[i];
        if ((context->service_team) && (tl_ctx == context->service_ctx)) {
            /* skip service context cause service team might be
               in use by other contexts */
            continue;
        }
        tl_lib = ucc_derived_of(tl_ctx->super.lib, ucc_tl_lib_t);
        if (tl_ctx->ref_count != 0 ) {
            ucc_info("tl ctx %s is still in use", tl_lib->iface->super.name);
        }
        tl_lib->iface->context.destroy(&tl_ctx->super);
    }

    if (context->service_team) {
        /* service team can now be safely destroyed since all other contexts
           have been cleaned up and can no longer use the service team */
        while (UCC_INPROGRESS ==
               (status = UCC_TL_CTX_IFACE(context->service_ctx)
                             ->team.destroy(&context->service_team->super))) {
            ucc_context_progress(context);
        }
        if (status < 0) {
            ucc_error("failed to destroy ctx service team");
        }
        ucc_tl_context_put(context->service_ctx);
        tl_lib = ucc_derived_of(context->service_ctx->super.lib, ucc_tl_lib_t);
        if (context->service_ctx->ref_count != 0 ) {
            ucc_info("tl ctx %s is still in use", tl_lib->iface->super.name);
        }
        tl_lib->iface->context.destroy(&context->service_ctx->super);
    }

    ucc_config_names_array_free(&context->net_devices);
    ucc_context_topo_cleanup(context->topo);
    ucc_progress_queue_finalize(context->pq);
    ucc_free(context->addr_storage.storage);
    ucc_free(context->all_tls.names);
    ucc_free(context->tl_ctx);
    ucc_free(context->ids.pool);
    ucc_spinlock_destroy(&context->ids.lock);
    ucc_free(context);
    return UCC_OK;
}

typedef struct ucc_context_progress_entry {
    ucc_list_link_t            list_elem;
    ucc_context_progress_fn_t  fn;
    void                      *arg;
} ucc_context_progress_entry_t;

ucc_status_t ucc_context_progress_register(ucc_context_t *ctx,
                                           ucc_context_progress_fn_t fn,
                                           void *progress_arg)
{
    ucc_context_progress_entry_t *entry =
        ucc_malloc(sizeof(*entry), "progress_entry");
    if (!entry) {
        ucc_error("failed to allocate %zd bytes for progress entry",
                  sizeof(*entry));
        return UCC_ERR_NO_MEMORY;
    }
    entry->fn  = fn;
    entry->arg = progress_arg;
    ucc_list_add_tail(&ctx->progress_list, &entry->list_elem);
    return UCC_OK;
}

ucc_status_t ucc_context_progress_deregister(ucc_context_t *ctx,
                                             ucc_context_progress_fn_t fn,
                                             void *progress_arg)
{
    ucc_context_progress_entry_t *entry, *tmp;
    ucc_list_for_each_safe(entry, tmp, &ctx->progress_list, list_elem) {
        if (entry->fn == fn && entry->arg == progress_arg) {
            ucc_list_del(&entry->list_elem);
            ucc_free(entry);
            return UCC_OK;
        }
    }
    return UCC_ERR_NOT_FOUND;
}

ucc_status_t ucc_context_progress(ucc_context_h context)
{
    static int                    call_num = 0;
    ucc_status_t                  status;
    ucc_context_progress_entry_t *entry;
    int                           is_empty;

    is_empty = ucc_progress_queue_is_empty(context->pq);
    if (ucc_likely(is_empty)) {
        call_num--;
        if (ucc_likely(call_num >= 0)) {
            return UCC_OK;
        }
        /* progress registered progress fns */
        ucc_list_for_each(entry, &context->progress_list, list_elem) {
            entry->fn(entry->arg);
        }
        call_num = context->throttle_progress;
        return UCC_OK;
    }

    /* the fn below returns int - number of completed tasks.
       TODO : do we need to handle it ? Maybe return to user
       as int as well? */
    status = (ucc_status_t)ucc_progress_queue(context->pq);
    return (status >= 0 ? UCC_OK : status);
}

static ucc_status_t ucc_context_pack_addr(ucc_context_t             *context,
                                          ucc_context_addr_len_t    *addr_len,
                                          int                       *n_packed,
                                          ucc_context_addr_header_t *h)
{
    ucc_context_addr_len_t total_len = 0;
    ptrdiff_t              offset    = 0;
    int                    i, packed, last_packed;
    ucc_base_ctx_attr_t    attr;
    ucc_cl_lib_t          *cl_lib;
    ucc_tl_lib_t          *tl_lib;
    ucc_status_t           status;


    attr.attr.mask = UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN;
    if (h) {
        attr.attr.mask |= UCC_CONTEXT_ATTR_FIELD_CTX_ADDR;
        offset      = (ptrdiff_t)UCC_CONTEXT_ADDR_DATA(h) - (ptrdiff_t)h;
        last_packed = 0;
    }
    packed = 0;

    for (i = 0; i < context->n_cl_ctx; i++) {
        cl_lib = ucc_derived_of(context->cl_ctx[i]->super.lib, ucc_cl_lib_t);
        attr.attr.ctx_addr = PTR_OFFSET(h, offset);
        status =
            cl_lib->iface->context.get_attr(&context->cl_ctx[i]->super, &attr);
        if (UCC_OK != status) {
            ucc_error("failed to query addr len from %s",
                      cl_lib->super.log_component.name);
            return status;
        }
        total_len += attr.attr.ctx_addr_len;
        packed++;
        if (h) {
            h->components[last_packed].id     = cl_lib->iface->super.id;
            h->components[last_packed].offset = offset;
            last_packed++;
            offset += attr.attr.ctx_addr_len;
        }
    }

    for (i = 0; i < context->n_tl_ctx; i++) {
        tl_lib = ucc_derived_of(context->tl_ctx[i]->super.lib, ucc_tl_lib_t);
        attr.attr.ctx_addr = PTR_OFFSET(h, offset);
        status =
            tl_lib->iface->context.get_attr(&context->tl_ctx[i]->super, &attr);
        if (UCC_OK != status) {
            ucc_error("failed to query addr len from %s",
                      tl_lib->super.log_component.name);
            return status;
        }
        total_len += attr.attr.ctx_addr_len;
        packed++;
        if (h) {
            h->components[last_packed].id     = tl_lib->iface->super.id;
            h->components[last_packed].offset = offset;
            last_packed++;
            offset += attr.attr.ctx_addr_len;
        }
    }

    if (addr_len) {
        *addr_len = total_len + UCC_CONTEXT_ADDR_HEADER_SIZE(packed);
    }

    if (n_packed) {
        *n_packed = packed;
    }
    return UCC_OK;
}

ucc_status_t ucc_context_get_attr(
    ucc_context_t *context, ucc_context_attr_t *context_attr)
{
    ucc_status_t               status     = UCC_OK;
    ucc_status_t               vis_status = UCC_OK;
    ucc_context_addr_header_t *h;

    if (context_attr->mask & (UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN |
                              UCC_CONTEXT_ATTR_FIELD_CTX_ADDR)) {
        if (!(context->attr.mask & UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN)) {
            /* addrlen is not computed yet - do it once and cache on
               context->attr */
            status = ucc_context_pack_addr(context, &context->attr.ctx_addr_len,
                                           &context->n_addr_packed, NULL);
            if (UCC_OK != status) {
                ucc_error("failed to calc ucc context address length");
                return status;
            }
            context->attr.mask |= UCC_CONTEXT_ATTR_FIELD_CTX_ADDR_LEN;
        }
        context_attr->ctx_addr_len = context->attr.ctx_addr_len;
    }

    if (context_attr->mask & UCC_CONTEXT_ATTR_FIELD_CTX_ADDR) {
        if (!(context->attr.mask & UCC_CONTEXT_ATTR_FIELD_CTX_ADDR)) {
            /* addr_len and n_packed are computed already */
            h = ucc_malloc(context->attr.ctx_addr_len, "ucc_context_address");
            if (!h) {
                ucc_error("failed to allocate %zd bytes for ucc_context_address",
                          context->attr.ctx_addr_len);
                return UCC_ERR_NO_MEMORY;
            }
            h->ctx_id    = context->id;
            h->host_info = ucc_local_host;

            vis_status = ucc_sysinfo_set_visible_devices(
                &h->host_info, UCC_SYSINFO_TYPE_NVLINK, NULL);
            if (vis_status != UCC_OK) {
                ucc_debug("failed to set visible GPU devices: %d",
                          vis_status);
            }

            vis_status = ucc_sysinfo_set_visible_devices(
                &h->host_info, UCC_SYSINFO_TYPE_IB, &context->net_devices);
            if (vis_status != UCC_OK) {
                ucc_debug("failed to set visible IB devices: %d",
                          vis_status);
            }
            h->n_components = context->n_addr_packed;
            status = ucc_context_pack_addr(context, NULL, NULL, h);
            if (UCC_OK != status) {
                ucc_error("failed to calc ucc context address length");
                return status;
            }
            context->attr.mask    |= UCC_CONTEXT_ATTR_FIELD_CTX_ADDR;
            context->attr.ctx_addr = (ucc_context_addr_h)h;
        }
        context_attr->ctx_addr = context->attr.ctx_addr;
    }

    if (context_attr->mask & UCC_CONTEXT_ATTR_FIELD_WORK_BUFFER_SIZE) {
        uint64_t            max_buffer_size = 0;
        int                 i;
        ucc_base_ctx_attr_t attr;
        ucc_tl_lib_t *      tl_lib;

        memset(&attr.attr, 0, sizeof(ucc_context_attr_t));
        attr.attr.mask = UCC_CONTEXT_ATTR_FIELD_WORK_BUFFER_SIZE;
        attr.attr.global_work_buffer_size = 0;
        for (i = 0; i < context->n_tl_ctx; i++) {
            tl_lib =
                ucc_derived_of(context->tl_ctx[i]->super.lib, ucc_tl_lib_t);
            status = tl_lib->iface->context.get_attr(&context->tl_ctx[i]->super,
                                                     &attr);
            if (UCC_OK != status) {
                ucc_error("failed to obtain global work buffer size");
                return status;
            }
            if (attr.attr.global_work_buffer_size > max_buffer_size) {
                max_buffer_size = attr.attr.global_work_buffer_size;
            }
        }
        context_attr->global_work_buffer_size = max_buffer_size;
    }

    return status;
}

ucc_status_t ucc_mem_map_import(ucc_context_h        context,
                                ucc_mem_map_mode_t   mode,
                                const ucc_mem_map_params_t *params, size_t *memh_size,
                                ucc_mem_map_mem_h *memh)
{
    ucc_context_t            *ctx    = (ucc_context_t *)context;
    ucc_status_t              status = UCC_OK;
    ucc_config_names_array_t *tls    = &ctx->all_tls;
    size_t                    offset = 0;
    int                       i;
    ucc_mem_map_memh_t       *local_memh;
    ucc_tl_lib_t             *tl_lib;

    if (!memh) {
        ucc_error("cannot import NULL memory handle");
        return UCC_ERR_INVALID_PARAM;
    }
    if (!*memh) {
        ucc_error("cannot import NULL *memh");
        return UCC_ERR_INVALID_PARAM;
    }
    if (!memh_size) {
        ucc_error("memh_size cannot be NULL");
        return UCC_ERR_INVALID_PARAM;
    }
    if (!params) {
        ucc_error("params cannot be NULL");
        return UCC_ERR_INVALID_PARAM;
    }

    local_memh = *memh;

    if (ctx->n_tl_ctx == 0) {
        ucc_debug("No TL contexts available for import");
        local_memh->tl_h    = NULL;
        local_memh->mode    = mode;
        local_memh->context = ctx;
        *memh_size          = 0;
        return UCC_OK;
    }

    /* memh should have been used in exchanges or from a remote process,
       addresses, etc. likely garbage. fix it */
    local_memh->tl_h = (ucc_mem_map_tl_t *)ucc_calloc(
        ucc_max(ctx->n_tl_ctx, (int)local_memh->num_tls),
        sizeof(ucc_mem_map_tl_t), "tl memh");
    if (!local_memh->tl_h) {
        ucc_error("failed to allocate tl memh for import");
        return UCC_ERR_NO_MEMORY;
    }

    for (i = 0; i < ctx->n_tl_ctx; i++) {
        offset = 0;
        for (int j = 0; j < local_memh->num_tls; j++) {
            char *name          = PTR_OFFSET(local_memh->pack_buffer, offset);
            size_t *packed_size = PTR_OFFSET(local_memh->pack_buffer, offset + UCC_MEM_MAP_TL_NAME_LEN);
            if (strcmp(name, tls->names[i]) == 0) {
                tl_lib = ucc_derived_of(ctx->tl_ctx[i]->super.lib, ucc_tl_lib_t);
                strncpy(local_memh->tl_h[j].tl_name, tls->names[i], UCC_MEM_MAP_TL_NAME_LEN - 1);
                status = tl_lib->iface->context.mem_map(
                    (const ucc_base_context_t *)ctx->tl_ctx[i], mode,
                    local_memh, &local_memh->tl_h[j]);
                if (status < UCC_ERR_NOT_IMPLEMENTED) {
                    ucc_error("failed to import mem map memh %d", status);
                    /* unmap slots that were successfully mapped using
                       name-based matching (data is indexed by exporter slot) */
                    for (int m = 0; m < (int)local_memh->num_tls; m++) {
                        if (!local_memh->tl_h[m].tl_data) {
                            continue;
                        }
                        for (int k = 0; k < ctx->n_tl_ctx; k++) {
                            if (strcmp(local_memh->tl_h[m].tl_name,
                                       tls->names[k]) == 0) {
                                ucc_tl_lib_t *rl = ucc_derived_of(
                                    ctx->tl_ctx[k]->super.lib, ucc_tl_lib_t);
                                rl->iface->context.mem_unmap(
                                    (const ucc_base_context_t *)ctx->tl_ctx[k],
                                    mode, &local_memh->tl_h[m]);
                                break;
                            }
                        }
                    }
                    ucc_free(local_memh->tl_h);
                    return status;
                }
            }
            offset += UCC_MEM_MAP_TL_NAME_LEN + sizeof(size_t) + *packed_size;
        }
    }
    local_memh->mode    = mode;
    /* fix context as it will be incorrect on a different system */
    local_memh->context = ctx;
    *memh_size          = 0;

    return status;
}

ucc_status_t ucc_mem_map_export(ucc_context_h         context,
                                ucc_mem_map_mode_t    mode,
                                const ucc_mem_map_params_t *params,
                                size_t               *memh_size,
                                ucc_mem_map_mem_h    *memh)
{
    ucc_context_t            *ctx             = (ucc_context_t *)context;
    size_t                    total_pack_size = 0;
    int                       packed_tls      = 0;
    size_t                    offset          = 0;
    ucc_config_names_array_t *tls_names       = &ctx->all_tls;
    ucc_mem_map_memh_t       *local_memh;
    ucc_mem_map_memh_t       *exported_memh;
    void                    **packed_buffers;
    ucc_status_t              status;
    ucc_tl_lib_t             *tl_lib;
    int                       i;
    int                       tls;
    int                       tlh_index;
    int                       n_buffers;

    if (mode != UCC_MEM_MAP_MODE_EXPORT_OFFLOAD && !params) {
        ucc_error("params cannot be NULL");
        return UCC_ERR_INVALID_PARAM;
    }

    if (ctx->n_tl_ctx == 0) {
        ucc_debug("No TL contexts available for export");
        return UCC_OK;
    }

    if (mode == UCC_MEM_MAP_MODE_EXPORT) {
        local_memh = (ucc_mem_map_memh_t *)ucc_calloc(1, sizeof(ucc_mem_map_memh_t),
                                                      "local memh");
        if (!local_memh) {
            ucc_error("failed to allocate a local memory handle");
            return UCC_ERR_NO_MEMORY;
        }

        local_memh->tl_h = (ucc_mem_map_tl_t *)ucc_calloc(
            ctx->n_tl_ctx, sizeof(ucc_mem_map_tl_t), "tl memh");
        if (!local_memh->tl_h) {
            ucc_error("failed to allocate a local memory handle");
            ucc_free(local_memh);
            return UCC_ERR_NO_MEMORY;
        }
        local_memh->address = params->segments[0].address;
        local_memh->len     = params->segments[0].len;
    } else {
        if (!memh) {
            ucc_error("unable to export map NULL memory handle");
            return UCC_ERR_INVALID_PARAM;
        }
        local_memh = *memh;
    }
    if (mode != UCC_MEM_MAP_MODE_EXPORT_OFFLOAD) {
        /* map all the memory */
        for (i = 0; i < ctx->n_tl_ctx; i++) {
            tl_lib = ucc_derived_of(ctx->tl_ctx[i]->super.lib, ucc_tl_lib_t);
            /* always treat as a local mem handle */
            status = tl_lib->iface->context.mem_map(
                (const ucc_base_context_t *)ctx->tl_ctx[i], mode,
                local_memh, &local_memh->tl_h[i]);
            if (status != UCC_OK) {
                if (status < UCC_ERR_NOT_IMPLEMENTED) {
                    ucc_error("failed to map memory");
                    goto failed_mem_map;
                }
                if (status == UCC_ERR_NOT_IMPLEMENTED ||
                    status == UCC_ERR_NOT_SUPPORTED) {
                    /* either not implemented or not supported, set memh to null */
                    local_memh->tl_h[i].packed_size = 0;
                }
            }
        }
    }
    packed_buffers =
        (void **)ucc_calloc(ucc_max(ctx->n_tl_ctx, (int)local_memh->num_tls),
                            sizeof(void *), "packed buffers");
    if (!packed_buffers) {
        if (mode == UCC_MEM_MAP_MODE_EXPORT) {
            ucc_free(local_memh->tl_h);
            ucc_free(local_memh);
        }
        ucc_error("failed to allocate space for packed buffers");
        return UCC_ERR_NO_MEMORY;
    }
    /* now pack all the memories */
    for (i = 0; i < ctx->n_tl_ctx; i++) {
        tl_lib = ucc_derived_of(ctx->tl_ctx[i]->super.lib, ucc_tl_lib_t);
        if (mode != UCC_MEM_MAP_MODE_EXPORT_OFFLOAD) {
            tlh_index = i;
        } else {
            tlh_index = -1;
            for (int j = 0; j < local_memh->num_tls; j++) {
                if (strcmp(local_memh->tl_h[j].tl_name, tls_names->names[i]) == 0) {
                    tlh_index = j;
                    break;
                }
            }
            if (tlh_index == -1) {
                /* this TL is not in the memory handle, goto next */
                continue;
            }
        }
        /* tl should set packed_size, allocate buffer, pack memh */
        status = tl_lib->iface->context.memh_pack(
            (const ucc_base_context_t *)ctx->tl_ctx[i],
            mode, &local_memh->tl_h[tlh_index], &packed_buffers[tlh_index]);
        if (status != UCC_OK) {
            if (status < UCC_ERR_NOT_IMPLEMENTED) {
                ucc_error("failed to pack memory handles");
                goto failed_pack;
            }
        }
        if (local_memh->tl_h[tlh_index].packed_size) {
            ++packed_tls;
        }
        total_pack_size += local_memh->tl_h[tlh_index].packed_size;
    }
    if (packed_tls == 0) {
        ucc_debug("No TLs available for packing");
        ucc_free(packed_buffers);
        if (mode == UCC_MEM_MAP_MODE_EXPORT) {
            ucc_free(local_memh->tl_h);
            ucc_free(local_memh);
            *memh = NULL;
        }
        *memh_size = 0;
        return UCC_OK;
    }

    /* allocate exported memh, copy items over */
    exported_memh = (ucc_mem_map_memh_t *)ucc_calloc(
        1,
        sizeof(ucc_mem_map_memh_t) + total_pack_size +
            2 * sizeof(size_t) * packed_tls,
        "exported memh");
    if (!exported_memh) {
        ucc_error("failed to allocate handle for exported buffers");
        status = UCC_ERR_NO_MEMORY;
        goto failed_pack;
    }

    /* copy or allocate depending on the mode */
    if (mode == UCC_MEM_MAP_MODE_EXPORT) {
        exported_memh->tl_h = (ucc_mem_map_tl_t *)ucc_calloc(
                packed_tls, sizeof(ucc_mem_map_tl_t), "packed tl memh");
        if (!exported_memh->tl_h) {
            ucc_error("failed to allocate handle for exported buffers' tl handles");
            status = UCC_ERR_NO_MEMORY;
            ucc_free(exported_memh);
            goto failed_pack;
        }
        for (i = 0, offset = 0, tls = 0; i < ctx->n_tl_ctx; i++) {
            if (local_memh->tl_h[i].packed_size) {
                strncpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                       local_memh->tl_h[i].tl_name, UCC_MEM_MAP_TL_NAME_LEN);
                offset += UCC_MEM_MAP_TL_NAME_LEN;
                memcpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                       &local_memh->tl_h[i].packed_size, sizeof(size_t));
                offset += sizeof(size_t);
                memcpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                       packed_buffers[i], local_memh->tl_h[i].packed_size);
                ucc_free(packed_buffers[i]);
                offset += local_memh->tl_h[i].packed_size;
                memcpy(&exported_memh->tl_h[tls++], &local_memh->tl_h[i],
                       sizeof(ucc_mem_map_tl_t));
            }
        }
    } else {
        exported_memh->tl_h = (ucc_mem_map_tl_t *)ucc_calloc(
            packed_tls, sizeof(ucc_mem_map_tl_t), "packed tl memh");
        if (!exported_memh->tl_h) {
            ucc_error("failed to allocate handle for exported buffers' tl handles");
            status = UCC_ERR_NO_MEMORY;
            ucc_free(exported_memh);
            goto failed_pack;
        }

        for (i = 0, offset = 0, tls = 0; i < (int)local_memh->num_tls; i++) {
            if (!local_memh->tl_h[i].packed_size) {
                ucc_free(packed_buffers[i]);
                continue;
            }
            strncpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                   local_memh->tl_h[i].tl_name, UCC_MEM_MAP_TL_NAME_LEN);
            offset += UCC_MEM_MAP_TL_NAME_LEN;
            memcpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                   &local_memh->tl_h[i].packed_size, sizeof(size_t));
            offset += sizeof(size_t);
            memcpy(PTR_OFFSET(exported_memh->pack_buffer, offset),
                   packed_buffers[i], local_memh->tl_h[i].packed_size);
            ucc_free(packed_buffers[i]);
            offset += local_memh->tl_h[i].packed_size;
            memcpy(&exported_memh->tl_h[tls++], &local_memh->tl_h[i],
                   sizeof(ucc_mem_map_tl_t));
        }
    }

    exported_memh->mode        = mode;
    exported_memh->context     = ctx;
    exported_memh->address     = local_memh->address;
    exported_memh->len         = local_memh->len;
    exported_memh->num_tls     = packed_tls;
    *memh                      = exported_memh;
    *memh_size                 = sizeof(ucc_mem_map_memh_t) + offset;
    ucc_free(local_memh->tl_h);
    ucc_free(local_memh);
    ucc_free(packed_buffers);
    return UCC_OK;
failed_pack:
    /* buffers are indexed by tlh_index, which may differ from the tl ctx
       index, so free the whole (calloc'd) array */
    n_buffers = ucc_max(ctx->n_tl_ctx, (int)local_memh->num_tls);
    for (int j = 0; j < n_buffers; j++) {
        ucc_free(packed_buffers[j]);
    }
    ucc_free(packed_buffers);
    i = ctx->n_tl_ctx;
failed_mem_map:
    if (mode == UCC_MEM_MAP_MODE_EXPORT_OFFLOAD) {
        /* no memory was mapped by this call and local_memh is owned by the
           caller: unmapping here would tear down the caller's imported
           mappings and free a handle we do not own. Leave *memh alone. */
        *memh_size = 0;
        return status;
    }
    for (int j = 0; j < i; j++) {
        tl_lib = ucc_derived_of(ctx->tl_ctx[j]->super.lib, ucc_tl_lib_t);
        tl_lib->iface->context.mem_unmap(
            (const ucc_base_context_t *)ctx->tl_ctx[j],
            mode, &local_memh->tl_h[j]);
    }
    ucc_free(local_memh->tl_h);
    ucc_free(local_memh);
    *memh      = NULL;
    *memh_size = 0;
    return status;
}

ucc_status_t ucc_mem_map(ucc_context_h context, ucc_mem_map_mode_t mode,
                         const ucc_mem_map_params_t *params, size_t *memh_size,
                         ucc_mem_map_mem_h *memh)
{
    if (mode >= UCC_MEM_MAP_MODE_LAST) {
        ucc_error("Invalid memory map mode: %d", mode);
        return UCC_ERR_INVALID_PARAM;
    }
    if (mode == UCC_MEM_MAP_MODE_IMPORT || mode == UCC_MEM_MAP_MODE_IMPORT_OFFLOAD) {
        return ucc_mem_map_import(context, mode, params, memh_size, memh);
    }
    if (!memh_size) {
        ucc_error("memh_size cannot be NULL");
        return UCC_ERR_INVALID_PARAM;
    }
    if (mode == UCC_MEM_MAP_MODE_EXPORT_OFFLOAD) {
        if (!memh || !*memh) {
            ucc_error("EXPORT_OFFLOAD requires a non-NULL *memh");
            return UCC_ERR_INVALID_PARAM;
        }
    } else {
        if (!params) {
            ucc_error("params cannot be NULL");
            return UCC_ERR_INVALID_PARAM;
        }
        if (params->n_segments != 1) {
            ucc_error("UCC only supports one mapping per call");
            return UCC_ERR_INVALID_PARAM;
        }
        if (!params->segments) {
            ucc_error("params->segments cannot be NULL");
            return UCC_ERR_INVALID_PARAM;
        }
    }
    return ucc_mem_map_export(context, mode, params, memh_size, memh);
}

ucc_status_t ucc_mem_unmap(ucc_mem_map_mem_h *memh)
{
    ucc_status_t              status = UCC_OK;
    ucc_context_t            *ctx;
    ucc_mem_map_memh_t       *lmemh;
    ucc_tl_lib_t             *tl_lib;
    int                       i;
    int                       j;
    ucc_config_names_array_t *tls;
    ucc_status_t              s;

    if (!memh) {
        ucc_warn("unable to free NULL memh");
        return UCC_ERR_INVALID_PARAM;
    }

    if (!*memh) {
        ucc_warn("unable to free NULL memory handle");
        return UCC_ERR_INVALID_PARAM;
    }

    lmemh  = *memh;
    ctx    = (ucc_context_t *)lmemh->context;
    tls    = &ctx->all_tls;
    for (i = 0; i < ctx->n_tl_ctx; i++) {
        for (j = 0; j < lmemh->num_tls; j++) {
            if (strcmp(lmemh->tl_h[j].tl_name, tls->names[i]) == 0) {
                tl_lib = ucc_derived_of(ctx->tl_ctx[i]->super.lib, ucc_tl_lib_t);
                s = tl_lib->iface->context.mem_unmap(
                    (const ucc_base_context_t *)ctx->tl_ctx[i], lmemh->mode,
                    &lmemh->tl_h[j]);
                if (s < UCC_ERR_NOT_IMPLEMENTED) {
                    ucc_error("error during unmap operation on TL %s",
                              lmemh->tl_h[j].tl_name);
                    status = s;
                }
            }
        }
    }

    /* Free the TL handles array if it was allocated separately */
    if (lmemh->tl_h) {
        ucc_free(lmemh->tl_h);
    }

    /* Free the memory handle structure */
    ucc_free(lmemh);
    *memh = NULL;

    return status;
}
