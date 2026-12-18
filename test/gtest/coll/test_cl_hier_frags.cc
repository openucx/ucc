/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "common/test_ucc.h"

extern "C" {
#include "schedule/ucc_schedule.h"
#include "schedule/ucc_schedule_pipelined.h"
}

#include <string>

/* CL/HIER fragment setup on two simulated nodes of 8 ranks */
class test_cl_hier_frags : public ucc::test {
protected:
    static const int np        = 16;
    static const int max_iters = 100000;

    UccJob                     *job;
    UccTeam_h                   team;
    std::vector<ucc_coll_req_h> reqs;
    bool                        hung;

    test_cl_hier_frags() : job(NULL), hung(false) {}

    ~test_cl_hier_frags()
    {
        if (hung) {
            /* queued tasks still reference the job: leak it, do not crash */
            new UccTeam_h(team);
            return;
        }
        for (auto r : reqs) {
            EXPECT_EQ(UCC_OK, ucc_collective_finalize(r));
        }
        team.reset();
        delete job;
    }

    void create_job(ucc_job_env_t env)
    {
        std::vector<int> ranks;

        env.push_back({"UCC_CLS", "basic,hier"});
        for (int r = 0; r < np; r++) {
            ranks.push_back(r);
        }
        job  = new UccJob(np, UccJob::UCC_JOB_CTX_GLOBAL, env);
        team = job->create_team(ranks);
    }

    /* Post every rank's req and progress all ranks; false on a hang */
    bool post_wait(std::vector<ucc_coll_req_h> &v,
                   std::vector<ucc_status_t> &st)
    {
        bool done;

        for (int r = 0; r < np; r++) {
            EXPECT_EQ(UCC_OK, ucc_collective_post(v[r]));
            reqs.push_back(v[r]);
        }
        st.assign(np, UCC_INPROGRESS);
        for (int i = 0; i < max_iters; i++) {
            done = true;
            for (int r = 0; r < np; r++) {
                ucc_context_progress(team->procs[r].p->ctx_h);
            }
            for (int r = 0; r < np; r++) {
                if (st[r] == UCC_INPROGRESS) {
                    st[r] = ucc_collective_test(v[r]);
                }
                done = done && (st[r] != UCC_INPROGRESS);
            }
            if (done) {
                return true;
            }
        }
        return false;
    }

    static void set_info(ucc_coll_buffer_info_t &info, void *buf, size_t len)
    {
        info.buffer   = buf;
        info.count    = len;
        info.datatype = UCC_DT_INT32;
        info.mem_type = UCC_MEMORY_TYPE_HOST;
    }

    /* Every subtask of every fragment of `req` */
    static std::vector<ucc_coll_task_t *> subtasks(ucc_coll_req_h req)
    {
        ucc_coll_task_t               *t = ucc_derived_of(req, ucc_coll_task_t);
        std::vector<ucc_coll_task_t *> v;
        std::vector<ucc_schedule_t *>  frags;
        ucc_schedule_pipelined_t      *sp;

        if (t->flags & UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE) {
            sp = (ucc_schedule_pipelined_t *)t;
            for (int f = 0; f < sp->n_frags; f++) {
                frags.push_back(sp->frags[f]);
            }
        } else {
            frags.push_back((ucc_schedule_t *)t);
        }
        for (auto f : frags) {
            for (uint32_t i = 0; i < f->n_tasks; i++) {
                v.push_back(f->tasks[i]);
            }
        }
        return v;
    }

    static bool in_buf(const void *p, const std::vector<int32_t> &buf)
    {
        const char *b = (const char *)buf.data();

        return ((const char *)p >= b) &&
               ((const char *)p < b + buf.size() * sizeof(int32_t));
    }
};

/* Frags beyond pdepth are reposted without re-init (persistent subtasks);
   reduce_2step stages on CL scratch drop the user's mapped-memory flags */
class test_cl_hier_frags_repost
    : public test_cl_hier_frags,
      public ::testing::WithParamInterface<
          std::tuple<std::string, std::string>> {
};

UCC_TEST_P(test_cl_hier_frags_repost, pipelined)
{
    const std::string                 alg   = std::get<0>(GetParam());
    const std::string                 pipe  = std::get<1>(GetParam());
    const size_t                      count = 1001;
    const int                         root  = 9;
    const bool                        reuse = (pipe == "reuse");
    const uint64_t                    mapped =
        UCC_COLL_ARGS_FLAG_MEM_MAPPED_BUFFERS |
        UCC_COLL_ARGS_FLAG_SRC_MEMH_GLOBAL | UCC_COLL_ARGS_FLAG_DST_MEMH_GLOBAL;
    int                               n_scratch = 0;
    std::vector<std::vector<int32_t>> src(np), dst(np);
    std::vector<ucc_coll_req_h>       v(np);
    std::vector<ucc_status_t>         st;
    ucc_job_env_t                     env;
    ucc_coll_type_t                   ct;
    ucc_coll_args_t                   args;
    ucc_coll_task_t                  *t;
    ucc_schedule_pipelined_t         *sp;
    std::string                       tune, var;

    if (alg == "split_rail" || alg == "rab") {
        ct   = UCC_COLL_TYPE_ALLREDUCE;
        tune = "allreduce:@" + alg;
        var  = "UCC_CL_HIER_ALLREDUCE_" +
              std::string(alg == "rab" ? "RAB" : "SPLIT_RAIL") + "_PIPELINE";
    } else {
        ct   = (alg == "bcast") ? UCC_COLL_TYPE_BCAST : UCC_COLL_TYPE_REDUCE;
        tune = alg + ":@2step";
        var  = std::string("UCC_CL_HIER_") +
              (alg == "bcast" ? "BCAST" : "REDUCE") + "_2STEP_PIPELINE";
    }
    env = {{"UCC_CL_HIER_TUNE", tune + ":0-inf:inf"}};
    if (pipe != "default") {
        env.push_back({var, reuse ? "thresh=0:nfrags=4:pdepth=2"
                                  : "thresh=0:nfrags=2:pdepth=2"});
    }
    create_job(env);
    for (int it = 0; it < 2; it++) {
        for (int r = 0; r < np; r++) {
            src[r].resize(count);
            dst[r].assign(count, -1);
            for (size_t i = 0; i < count; i++) {
                src[r][i] = (ct == UCC_COLL_TYPE_BCAST && r != root)
                                ? -1 : r + it + (int)i;
            }
            args           = {};
            args.coll_type = ct;
            args.root      = root;
            args.op        = UCC_OP_SUM;
            set_info(args.src.info, src[r].data(), count);
            set_info(args.dst.info, dst[r].data(), count);
            if (ct == UCC_COLL_TYPE_REDUCE) {
                args.mask  |= UCC_COLL_ARGS_FIELD_FLAGS;
                args.flags |= mapped;
            }
            ASSERT_EQ(UCC_OK,
                      ucc_collective_init(&args, &v[r], team->procs[r].team));
            t = ucc_derived_of(v[r], ucc_coll_task_t);
            ASSERT_STREQ("CL_HIER", t->team->context->lib->log_component.name);
            EXPECT_FALSE(UCC_IS_PERSISTENT(t->bargs.args)) << "rank " << r;
            if (pipe != "default") {
                sp = ucc_derived_of(t, ucc_schedule_pipelined_t);
                ASSERT_TRUE(t->flags &
                            UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE);
                ASSERT_EQ(2, sp->n_frags);
                ASSERT_EQ(reuse ? 4 : 2, sp->super.n_tasks);
            }
            for (auto c : subtasks(v[r])) {
                const char *tl = c->team->context->lib->log_component.name;

                EXPECT_EQ(reuse, (bool)UCC_IS_PERSISTENT(c->bargs.args))
                    << "rank " << r << " " << tl;
                /* Stages on CL scratch must not claim the user's mapping */
                if (ct == UCC_COLL_TYPE_REDUCE && r != root &&
                    !in_buf(c->bargs.args.dst.info.buffer, dst[r])) {
                    EXPECT_EQ(0, c->bargs.args.flags & mapped)
                        << "rank " << r << " " << tl;
                    n_scratch++;
                }
            }
        }
        if (!post_wait(v, st)) {
            hung = true;
            FAIL() << "hang in " << alg << " " << it;
        }
        for (int r = 0; r < np; r++) {
            ASSERT_EQ(UCC_OK, st[r]) << "rank " << r;
            for (size_t i = 0; i < count; i++) {
                if (ct == UCC_COLL_TYPE_ALLREDUCE ||
                    (ct == UCC_COLL_TYPE_REDUCE && r == root)) {
                    ASSERT_EQ(np * (np - 1) / 2 + np * (it + (int)i), dst[r][i])
                        << alg << " " << it << " rank " << r << " at " << i;
                } else if (ct == UCC_COLL_TYPE_BCAST) {
                    ASSERT_EQ(root + it + (int)i, src[r][i])
                        << alg << " " << it << " rank " << r << " at " << i;
                }
            }
        }
    }
    EXPECT_EQ(ct == UCC_COLL_TYPE_REDUCE, n_scratch > 0);
}

INSTANTIATE_TEST_CASE_P(
    , test_cl_hier_frags_repost,
    ::testing::Combine(
        ::testing::Values("split_rail", "rab", "bcast", "reduce"),
        ::testing::Values("reuse", "fit", "default")));

/* A split_rail frag init that fails at its node reduce_scatterv frees the
   frag's counts (check leaks: valgrind); unpipelined rab runs instead. */
UCC_TEST_F(test_cl_hier_frags, split_rail_frag_decline)
{
    const size_t                      count = 1001;
    std::vector<std::vector<int32_t>> src(np), dst(np);
    std::vector<ucc_coll_req_h>       v(np);
    std::vector<ucc_status_t>         st;
    ucc_coll_args_t                   args;
    ucc_coll_task_t                  *t;

    create_job({{"UCC_CL_HIER_TUNE", "allreduce:@split_rail:0-inf:inf"},
                {"UCC_CL_HIER_ALLREDUCE_SPLIT_RAIL_PIPELINE",
                 "thresh=0:nfrags=4:pdepth=2"},
                {"UCC_TL_UCP_TUNE", "reduce_scatterv:0"}});
    for (int r = 0; r < np; r++) {
        src[r].resize(count);
        dst[r].assign(count, -1);
        for (size_t i = 0; i < count; i++) {
            src[r][i] = r + (int)i;
        }
        args           = {};
        args.coll_type = UCC_COLL_TYPE_ALLREDUCE;
        args.op        = UCC_OP_SUM;
        set_info(args.src.info, src[r].data(), count);
        set_info(args.dst.info, dst[r].data(), count);
        ASSERT_EQ(UCC_OK,
                  ucc_collective_init(&args, &v[r], team->procs[r].team));
        t = ucc_derived_of(v[r], ucc_coll_task_t);
        EXPECT_STREQ("CL_HIER", t->team->context->lib->log_component.name);
        EXPECT_FALSE(t->flags & UCC_COLL_TASK_FLAG_IS_PIPELINED_SCHEDULE);
    }
    if (!post_wait(v, st)) {
        hung = true;
        FAIL() << "hang in allreduce";
    }
    for (int r = 0; r < np; r++) {
        ASSERT_EQ(UCC_OK, st[r]) << "rank " << r;
        for (size_t i = 0; i < count; i++) {
            ASSERT_EQ(np * (np - 1) / 2 + np * (int)i, dst[r][i])
                << "rank " << r << " at " << i;
        }
    }
}
