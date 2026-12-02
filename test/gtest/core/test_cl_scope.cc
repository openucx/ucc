/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

extern "C" {
#include "core/ucc_context.h"
#include "components/cl/ucc_cl.h"
}
#include <common/test_ucc.h>
#include <algorithm>
#include <set>
#include <string>
#include <vector>

class test_cl_scope : public ucc::test {
  public:
    void check_scopes(const char *cls)
    {
        ucc_job_env_t env = {{"UCC_CLS", cls}};
        /* Load the component framework: when this test runs first in the
           binary nothing has called ucc_constructor() yet, and the skip
           guard below needs the CL framework populated (it is a no-op when
           the framework is already up). */
        EXPECT_EQ(UCC_OK, ucc_constructor());
        /* Skip the test if any requested CL is not built into this UCC
           (e.g. --with-cls=basic without hier). Requesting an unknown CL
           makes ucc_init fail, so UccJob throws before any scope assertion
           runs. */
        {
            std::string s(cls);
            size_t      start = 0;
            while (true) {
                size_t      end  = s.find(',', start);
                std::string name = s.substr(start, end - start);
                if (!name.empty() && (name != "all") &&
                    (ucc_get_component(
                         &ucc_global_config.cl_framework, name.c_str()) ==
                     NULL)) {
                    GTEST_SKIP()
                        << "CL " << name << " is not built in this UCC";
                }
                if (end == std::string::npos) {
                    break;
                }
                start = end + 1;
            }
        }
        UccJob         job(2, UccJob::UCC_JOB_CTX_GLOBAL, env);
        ucc_context_t *ctx = (ucc_context_t *)job.procs[0]->ctx_h;
        std::set<int>  seen;
        std::vector<std::pair<std::string, int>> v;

        ASSERT_GT(ctx->n_cl_ctx, 0u);
        for (unsigned i = 0; i < ctx->n_cl_ctx; i++) {
            int s = ctx->cl_ctx[i]->scope;
            EXPECT_GE(s, 0);
            EXPECT_LT(s, UCC_TEAM_SCOPE_MAX_CLS);
            EXPECT_NE(s, UCC_TEAM_SCOPE_CORE);
            EXPECT_TRUE(seen.insert(s).second) << "duplicate scope " << s;
            v.push_back({UCC_CL_CTX_IFACE(ctx->cl_ctx[i])->super.name, s});
        }
        /* scopes follow name order */
        std::sort(v.begin(), v.end());
        for (unsigned i = 0; i < v.size(); i++) {
            EXPECT_EQ((int)i, v[i].second) << v[i].first;
        }
    }
};

UCC_TEST_F(test_cl_scope, basic)
{
    check_scopes("basic");
}

UCC_TEST_F(test_cl_scope, basic_hier)
{
    check_scopes("basic,hier");
}

UCC_TEST_F(test_cl_scope, order_independent)
{
    check_scopes("hier,basic");
}

UCC_TEST_F(test_cl_scope, all)
{
    check_scopes("all");
}
