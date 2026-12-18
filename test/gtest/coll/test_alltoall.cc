/**
 * Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "common/test_ucc.h"
#include "utils/ucc_math.h"
#include <cstring>

extern "C" {
#include "schedule/ucc_schedule.h"
}

using Param_0 = std::tuple<int, ucc_datatype_t, ucc_memory_type_t, gtest_ucc_inplace_t, int>;
using Param_1 = std::tuple<ucc_datatype_t, ucc_memory_type_t, gtest_ucc_inplace_t, int>;

class test_alltoall : public UccCollArgs, public ucc::test
{
public:
    uint64_t coll_mask;
    uint64_t coll_flags;

    test_alltoall() : coll_mask(0), coll_flags(0) {}

    /* Collect ranks from a static team and create an onesided team in job. */
    UccTeam_h make_dyn_seg_team(UccJob &job, int team_id)
    {
        UccTeam_h        ref_team = UccJob::getStaticTeams()[team_id];
        bool             is_contig = true;
        std::vector<int> reference_ranks;

        for (auto i = 0; i < ref_team->n_procs; i++) {
            int rank = ref_team->procs[i].p->job_rank;
            reference_ranks.push_back(rank);
            if (is_contig && i > 0 &&
                (rank - reference_ranks[i - 1] > 1 ||
                 reference_ranks[i - 1] - rank > 1)) {
                is_contig = false;
            }
        }
        return job.create_team(reference_ranks, true, is_contig, true);
    }

    void data_init(int nprocs, ucc_datatype_t dtype,
                   size_t single_rank_count, UccCollCtxVec &ctxs,
                   UccTeam_h team, bool persistent)
    {
        bool  is_onesided = (NULL != team);
        void *sbuf;
        void *rbuf;
        long *work_buf;

        ctxs.resize(nprocs);
        for (auto i = 0; i < nprocs; i++) {
            ucc_coll_args_t *coll =
                (ucc_coll_args_t *)calloc(1, sizeof(ucc_coll_args_t));

            ctxs[i] =
                (gtest_ucc_coll_ctx_t *)calloc(1, sizeof(gtest_ucc_coll_ctx_t));
            ctxs[i]->args = coll;

            coll->mask              = coll_mask;
            coll->coll_type         = UCC_COLL_TYPE_ALLTOALL;
            coll->src.info.mem_type = mem_type;
            coll->src.info.count    = (ucc_count_t)single_rank_count * nprocs;
            coll->src.info.datatype = dtype;
            coll->dst.info.mem_type = mem_type;
            coll->dst.info.count    = (ucc_count_t)single_rank_count * nprocs;
            coll->dst.info.datatype = dtype;

            ctxs[i]->init_buf = ucc_malloc(
                ucc_dt_size(dtype) * single_rank_count * nprocs, "init buf");
            EXPECT_NE(ctxs[i]->init_buf, nullptr);
            for (int r = 0; r < nprocs; r++) {
                size_t rank_size = ucc_dt_size(dtype) * single_rank_count;
                alltoallx_init_buf(r, i,
                                   (uint8_t *)ctxs[i]->init_buf + r * rank_size,
                                   rank_size);
            }
            if (is_onesided) {
                sbuf        = team->procs[i].p->onesided_buf[0];
                rbuf        = team->procs[i].p->onesided_buf[1];
                work_buf    = (long *)team->procs[i].p->onesided_buf[2];
                coll->mask  |= UCC_COLL_ARGS_FIELD_FLAGS |
                             UCC_COLL_ARGS_FIELD_GLOBAL_WORK_BUFFER;
                coll->flags |= UCC_COLL_ARGS_FLAG_MEM_MAPPED_BUFFERS;
                coll->src.info.buffer    = sbuf;
                coll->src.info.mem_type  = UCC_MEMORY_TYPE_HOST;
                coll->dst.info.buffer    = rbuf;
                coll->dst.info.mem_type  = UCC_MEMORY_TYPE_HOST;
                coll->global_work_buffer = work_buf;
            } else {
                UCC_CHECK(ucc_mc_alloc(
                    &ctxs[i]->dst_mc_header,
                    ucc_dt_size(dtype) * single_rank_count * nprocs, mem_type));
                coll->dst.info.buffer = ctxs[i]->dst_mc_header->addr;
            }
            if (TEST_INPLACE == inplace) {
                coll->mask |= UCC_COLL_ARGS_FIELD_FLAGS;
                coll->flags |= UCC_COLL_ARGS_FLAG_IN_PLACE;
                UCC_CHECK(ucc_mc_memcpy(
                    coll->dst.info.buffer, ctxs[i]->init_buf,
                    ucc_dt_size(dtype) * single_rank_count * nprocs, mem_type,
                    UCC_MEMORY_TYPE_HOST));
            } else {
                if (!is_onesided) {
                    UCC_CHECK(ucc_mc_alloc(&ctxs[i]->src_mc_header,
                                           ucc_dt_size(dtype) *
                                               single_rank_count * nprocs,
                                           mem_type));
                    coll->src.info.buffer = ctxs[i]->src_mc_header->addr;
                }
                UCC_CHECK(ucc_mc_memcpy(
                    coll->src.info.buffer, ctxs[i]->init_buf,
                    ucc_dt_size(dtype) * single_rank_count * nprocs, mem_type,
                    UCC_MEMORY_TYPE_HOST));
            }

            if (persistent) {
                coll->mask  |= UCC_COLL_ARGS_FIELD_FLAGS;
                coll->flags |= UCC_COLL_ARGS_FLAG_PERSISTENT;
            }
        }
    }

    void data_init(int nprocs, ucc_datatype_t dtype, size_t single_rank_count,
                   UccCollCtxVec &ctxs, bool persistent = false)
    {
        data_init(nprocs, dtype, single_rank_count, ctxs, NULL, persistent);
    }

    void reset(UccCollCtxVec ctxs)
    {
        for (auto r = 0; r < ctxs.size(); r++) {
            ucc_coll_args_t *coll  = ctxs[r]->args;
            size_t single_rank_count = coll->dst.info.count / ctxs.size();
            ucc_datatype_t   dtype = coll->dst.info.datatype;
            clear_buffer(coll->dst.info.buffer,
                         single_rank_count * ucc_dt_size(dtype), mem_type, 0);
            if (TEST_INPLACE == inplace) {
                UCC_CHECK(ucc_mc_memcpy(
                    (void *)(ptrdiff_t)coll->dst.info.buffer, ctxs[r]->init_buf,
                    ucc_dt_size(dtype) * single_rank_count, mem_type,
                    UCC_MEMORY_TYPE_HOST));
            }
        }
    }

    void data_fini(UccCollCtxVec ctxs)
    {
        for (gtest_ucc_coll_ctx_t* ctx : ctxs) {
            ucc_coll_args_t* coll = ctx->args;
            if (coll->src.info.buffer) { /* no inplace */
                UCC_CHECK(ucc_mc_free(ctx->src_mc_header));
            }
            UCC_CHECK(ucc_mc_free(ctx->dst_mc_header));
            ucc_free(ctx->init_buf);
            free(coll);
            free(ctx);
        }
        ctxs.clear();
    }

    void data_fini_onesided(UccCollCtxVec ctxs)
    {
        for (gtest_ucc_coll_ctx_t *ctx : ctxs) {
            ucc_free(ctx->init_buf);
            free(ctx->args);
            free(ctx);
        }
        ctxs.clear();
    }

    bool data_validate(UccCollCtxVec ctxs)
    {
        bool                   ret = true;
        std::vector<uint8_t *> dsts(ctxs.size());

        if (UCC_MEMORY_TYPE_HOST != mem_type) {
            for (int r = 0; r < ctxs.size(); r++) {
                size_t buf_size =
                    ucc_dt_size(ctxs[r]->args->dst.info.datatype) *
                    (size_t)ctxs[r]->args->dst.info.count;
                dsts[r] = (uint8_t *) ucc_malloc(buf_size, "dsts buf");
                EXPECT_NE(dsts[r], nullptr);
                UCC_CHECK(ucc_mc_memcpy(dsts[r], ctxs[r]->args->dst.info.buffer,
                                        buf_size, UCC_MEMORY_TYPE_HOST, mem_type));
            }
        } else {
            for (int r = 0; r < ctxs.size(); r++) {
                dsts[r] = (uint8_t *)(ctxs[r]->args->dst.info.buffer);
            }
        }
        for (int r = 0; r < ctxs.size(); r++) {
            ucc_coll_args_t* coll = ctxs[r]->args;

            for (int i = 0; i < ctxs.size(); i++) {
                size_t rank_size = ucc_dt_size(coll->dst.info.datatype) *
                                   (size_t)(coll->dst.info.count / ctxs.size());
                if (0 != alltoallx_validate_buf(i, r, (uint8_t*)dsts[r] +
                                                rank_size * i, rank_size)) {
                    ret = false;
                    break;
                }
            }
        }
        if (UCC_MEMORY_TYPE_HOST != mem_type) {
            for (int r = 0; r < ctxs.size(); r++) {
                ucc_free(dsts[r]);
            }
        }
        return ret;
    }
};

class test_alltoall_0 : public test_alltoall,
        public ::testing::WithParamInterface<Param_0> {};

UCC_TEST_P(test_alltoall_0, single)
{
    const int            team_id  = std::get<0>(GetParam());
    const ucc_datatype_t dtype    = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace  = std::get<3>(GetParam());
    const int            count    = std::get<4>(GetParam());
    UccTeam_h            team     = UccJob::getStaticTeams()[team_id];
    int                  size     = team->procs.size();
    UccCollCtxVec        ctxs;

    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);

    data_init(size, dtype, count, ctxs, false);
    UccReq    req(team, ctxs);
    req.start();
    req.wait();
    EXPECT_EQ(true, data_validate(ctxs));
    data_fini(ctxs);
}

UCC_TEST_P(test_alltoall_0, single_onesided)
{
    const int            team_id        = std::get<0>(GetParam());
    const ucc_datatype_t dtype          = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type       = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace        = std::get<3>(GetParam());
    const int            count          = std::get<4>(GetParam());
    UccTeam_h            reference_team = UccJob::getStaticTeams()[team_id];
    int                  size           = reference_team->procs.size();
    ucc_job_env_t        env       = {{"UCC_TL_UCP_TUNE", "alltoall:0-inf:@1"}};
    bool                 is_contig = true;
    UccJob               job(size, UccJob::UCC_JOB_CTX_GLOBAL_ONESIDED, env);
    UccTeam_h            team;
    std::vector<int>     reference_ranks;
    UccCollCtxVec        ctxs;

    for (auto i = 0; i < reference_team->n_procs; i++) {
        int rank = reference_team->procs[i].p->job_rank;
        reference_ranks.push_back(rank);
        if (is_contig && i > 0 &&
            (rank - reference_ranks[i - 1] > 1 ||
             reference_ranks[i - 1] - rank > 1)) {
            is_contig = false;
        }
    }
    team = job.create_team(reference_ranks, true, is_contig, true);
    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);
    data_init(size, dtype, count, ctxs, team, false);
    UccReq req(team, ctxs);
    req.start();
    req.wait();
    EXPECT_EQ(true, data_validate(ctxs));
    data_fini_onesided(ctxs);
}

UCC_TEST_P(test_alltoall_0, single_onesided_dynamic_segment)
{
    const int            team_id  = std::get<0>(GetParam());
    const ucc_datatype_t dtype    = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace  = std::get<3>(GetParam());
    const int            count    = std::get<4>(GetParam());
    int                  size     = UccJob::getStaticTeams()[team_id]->procs.size();
    ucc_job_env_t        env      = {{"UCC_TL_UCP_TUNE", "alltoall:0-inf:@onesided"}};
    UccJob               job(size, UccJob::UCC_JOB_CTX_GLOBAL_ONESIDED, env);
    UccTeam_h            team     = make_dyn_seg_team(job, team_id);
    UccCollCtxVec        ctxs;

    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);
    /* for dynamic segments, setup as onesided and override the mask/flags */
    data_init(size, dtype, count, ctxs, team, false);
    size_t             len      = ucc_dt_size(dtype) * (size_t)count * size;
    std::vector<void *> dyn_src(ctxs.size()), dyn_dst(ctxs.size());
    for (auto i = 0; i < ctxs.size(); i++) {
        ctxs[i]->args->mask  = UCC_COLL_ARGS_FIELD_GLOBAL_WORK_BUFFER |
                               (ctxs[i]->args->mask & UCC_COLL_ARGS_FIELD_FLAGS);
        ctxs[i]->args->flags &= UCC_COLL_ARGS_FLAG_IN_PLACE;
        /* fresh unregistered buffers: force the exchanged-handle lookup path
         * instead of the context-segment fast path */
        dyn_src[i] = ucc_malloc(len, "dyn src");
        dyn_dst[i] = ucc_malloc(len, "dyn dst");
        EXPECT_NE(dyn_src[i], nullptr);
        EXPECT_NE(dyn_dst[i], nullptr);
        memcpy(dyn_src[i], ctxs[i]->args->src.info.buffer, len);
        memset(dyn_dst[i], 0, len);
        ctxs[i]->args->src.info.buffer = dyn_src[i];
        ctxs[i]->args->dst.info.buffer = dyn_dst[i];
    }
    UccReq req(team, ctxs);
    req.start();
    req.wait();
    EXPECT_EQ(true, data_validate(ctxs));
    /* buffers must outlive the request */
    for (auto i = 0; i < ctxs.size(); i++) {
        ucc_free(dyn_src[i]);
        ucc_free(dyn_dst[i]);
    }
    data_fini_onesided(ctxs);
}

UCC_TEST_P(test_alltoall_0, persistent_dynamic_segment_get)
{
    const int            team_id  = std::get<0>(GetParam());
    const ucc_datatype_t dtype    = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace  = std::get<3>(GetParam());
    const int            count    = std::get<4>(GetParam());
    int                  size     = UccJob::getStaticTeams()[team_id]->procs.size();
    ucc_job_env_t        env      = {{"UCC_TL_UCP_TUNE", "alltoall:0-inf:@onesided"},
                                     {"UCC_TL_UCP_ALLTOALL_ONESIDED_ALG", "get"}};
    UccJob               job(size, UccJob::UCC_JOB_CTX_GLOBAL_ONESIDED, env);
    UccTeam_h            team     = make_dyn_seg_team(job, team_id);
    UccCollCtxVec        ctxs;

    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);
    /* persistent=true so the request may be re-posted across iterations */
    data_init(size, dtype, count, ctxs, team, true);
    size_t             len      = ucc_dt_size(dtype) * (size_t)count * size;
    std::vector<void *> dyn_src(ctxs.size()), dyn_dst(ctxs.size());
    for (auto i = 0; i < ctxs.size(); i++) {
        ctxs[i]->args->mask  = UCC_COLL_ARGS_FIELD_GLOBAL_WORK_BUFFER |
                               (ctxs[i]->args->mask & UCC_COLL_ARGS_FIELD_FLAGS);
        /* keep IN_PLACE and PERSISTENT; drop any buffer/memh flags that would
         * bypass the dynamic-segment exchange path */
        ctxs[i]->args->flags &= (UCC_COLL_ARGS_FLAG_IN_PLACE |
                                 UCC_COLL_ARGS_FLAG_PERSISTENT);
        /* fresh unregistered buffers: force the exchanged-handle lookup path
         * instead of the context-segment fast path */
        dyn_src[i] = ucc_malloc(len, "dyn src");
        dyn_dst[i] = ucc_malloc(len, "dyn dst");
        EXPECT_NE(dyn_src[i], nullptr);
        EXPECT_NE(dyn_dst[i], nullptr);
        memcpy(dyn_src[i], ctxs[i]->args->src.info.buffer, len);
        memset(dyn_dst[i], 0, len);
        ctxs[i]->args->src.info.buffer = dyn_src[i];
        ctxs[i]->args->dst.info.buffer = dyn_dst[i];
    }
    UccReq req(team, ctxs);
    for (int n = 0; n < 3; n++) {
        req.start();
        req.wait();
        EXPECT_EQ(true, data_validate(ctxs));
        reset(ctxs);
    }
    /* buffers must outlive the request */
    for (auto i = 0; i < ctxs.size(); i++) {
        ucc_free(dyn_src[i]);
        ucc_free(dyn_dst[i]);
    }
    data_fini_onesided(ctxs);
}

UCC_TEST_P(test_alltoall_0, persistent_dynamic_segment_put)
{
    const int            team_id  = std::get<0>(GetParam());
    const ucc_datatype_t dtype    = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace  = std::get<3>(GetParam());
    const int            count    = std::get<4>(GetParam());
    int                  size     = UccJob::getStaticTeams()[team_id]->procs.size();
    ucc_job_env_t        env      = {{"UCC_TL_UCP_TUNE", "alltoall:0-inf:@onesided"},
                                     {"UCC_TL_UCP_ALLTOALL_ONESIDED_ALG", "put"}};
    UccJob               job(size, UccJob::UCC_JOB_CTX_GLOBAL_ONESIDED, env);
    UccTeam_h            team     = make_dyn_seg_team(job, team_id);
    UccCollCtxVec        ctxs;

    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);
    /* persistent=true so the request may be re-posted across iterations */
    data_init(size, dtype, count, ctxs, team, true);
    size_t             len      = ucc_dt_size(dtype) * (size_t)count * size;
    std::vector<void *> dyn_src(ctxs.size()), dyn_dst(ctxs.size());
    for (auto i = 0; i < ctxs.size(); i++) {
        ctxs[i]->args->mask  = UCC_COLL_ARGS_FIELD_GLOBAL_WORK_BUFFER |
                               (ctxs[i]->args->mask & UCC_COLL_ARGS_FIELD_FLAGS);
        /* keep IN_PLACE and PERSISTENT; drop any buffer/memh flags that would
         * bypass the dynamic-segment exchange path */
        ctxs[i]->args->flags &= (UCC_COLL_ARGS_FLAG_IN_PLACE |
                                 UCC_COLL_ARGS_FLAG_PERSISTENT);
        /* fresh unregistered buffers: force the exchanged-handle lookup path
         * instead of the context-segment fast path */
        dyn_src[i] = ucc_malloc(len, "dyn src");
        dyn_dst[i] = ucc_malloc(len, "dyn dst");
        EXPECT_NE(dyn_src[i], nullptr);
        EXPECT_NE(dyn_dst[i], nullptr);
        memcpy(dyn_src[i], ctxs[i]->args->src.info.buffer, len);
        memset(dyn_dst[i], 0, len);
        ctxs[i]->args->src.info.buffer = dyn_src[i];
        ctxs[i]->args->dst.info.buffer = dyn_dst[i];
    }
    UccReq req(team, ctxs);
    for (int n = 0; n < 3; n++) {
        req.start();
        req.wait();
        EXPECT_EQ(true, data_validate(ctxs));
        reset(ctxs);
    }
    /* buffers must outlive the request */
    for (auto i = 0; i < ctxs.size(); i++) {
        ucc_free(dyn_src[i]);
        ucc_free(dyn_dst[i]);
    }
    data_fini_onesided(ctxs);
}

UCC_TEST_P(test_alltoall_0, single_persistent)
{
    const int            team_id  = std::get<0>(GetParam());
    const ucc_datatype_t dtype    = std::get<1>(GetParam());
    ucc_memory_type_t    mem_type = std::get<2>(GetParam());
    gtest_ucc_inplace_t  inplace  = std::get<3>(GetParam());
    const int            count    = std::get<4>(GetParam());
    UccTeam_h            team     = UccJob::getStaticTeams()[team_id];
    int                  size     = team->procs.size();
    const int            n_calls  = 3;
    UccCollCtxVec        ctxs;

    this->set_inplace(inplace);
    SET_MEM_TYPE(mem_type);

    data_init(size, dtype, count, ctxs, true);
    UccReq req(team, ctxs);

    for (auto i = 0; i < n_calls; i++) {
        req.start();
        req.wait();
        EXPECT_EQ(true, data_validate(ctxs));
        reset(ctxs);
    }
    data_fini(ctxs);
}

INSTANTIATE_TEST_CASE_P(
    , test_alltoall_0,
    ::testing::Combine(
        ::testing::Range(1, UccJob::nStaticTeams), // team_ids
        PREDEFINED_DTYPES,
#ifdef HAVE_CUDA
        ::testing::Values(UCC_MEMORY_TYPE_HOST, UCC_MEMORY_TYPE_CUDA,
                          UCC_MEMORY_TYPE_CUDA_MANAGED),
#else
        ::testing::Values(UCC_MEMORY_TYPE_HOST),
#endif
        ::testing::Values(/*TEST_INPLACE,*/ TEST_NO_INPLACE),
        ::testing::Values(1,3)));

/* In-place alltoall may leave src.info unset: bruck must decline before it
   reads the src datatype (none of TL/UCP's alltoall algs runs in place) */
UCC_TEST_F(test_alltoall, bruck_inplace_unset_src)
{
    const int                         n     = 4;
    const size_t                      count = 8;
    UccJob                            job(n, UccJob::UCC_JOB_CTX_GLOBAL,
                                          {{"UCC_TLS", "ucp"},
                                           {"UCC_TL_UCP_TUNE",
                                            "alltoall:0-inf:@bruck:inf"}});
    UccTeam_h                         team = job.create_team(n);
    std::vector<std::vector<int32_t>> buf(n);
    ucc_coll_args_t                   args;
    ucc_coll_req_h                    req;

    for (int r = 0; r < n; r++) {
        buf[r].assign(count * n, r);
        memset(&args, 0, sizeof(args));
        args.coll_type         = UCC_COLL_TYPE_ALLTOALL;
        args.mask              = UCC_COLL_ARGS_FIELD_FLAGS;
        args.flags             = UCC_COLL_ARGS_FLAG_IN_PLACE;
        /* garbage a caller may leave: a generic dt at an unmapped address */
        args.src.info.count    = SIZE_MAX;
        args.src.info.datatype = (ucc_datatype_t)0xdead0000 |
                                 UCC_DATATYPE_GENERIC;
        args.dst.info.buffer   = buf[r].data();
        args.dst.info.count    = count * n;
        args.dst.info.datatype = UCC_DT_INT32;
        args.dst.info.mem_type = UCC_MEMORY_TYPE_HOST;
        EXPECT_EQ(UCC_ERR_NOT_SUPPORTED,
                  ucc_collective_init(&args, &req, team->procs[r].team))
            << "rank " << r;
    }
}

class test_alltoall_1 : public test_alltoall,
        public ::testing::WithParamInterface<Param_1> {};

UCC_TEST_P(test_alltoall_1, multiple)
{
    const ucc_datatype_t       dtype    = std::get<0>(GetParam());
    ucc_memory_type_t          mem_type = std::get<1>(GetParam());
    gtest_ucc_inplace_t        inplace  = std::get<2>(GetParam());
    const int                  count    = std::get<3>(GetParam());
    std::vector<UccReq>        reqs;
    std::vector<UccCollCtxVec> ctxs;

    for (int tid = 0; tid < UccJob::nStaticTeams; tid++) {
        UccTeam_h       team = UccJob::getStaticTeams()[tid];
        int             size = team->procs.size();
        UccCollCtxVec   ctx;

        this->set_inplace(inplace);
        SET_MEM_TYPE(mem_type);

        data_init(size, dtype, count, ctx, false);
        reqs.push_back(UccReq(team, ctx));
        ctxs.push_back(ctx);
    }
    UccReq::startall(reqs);
    UccReq::waitall(reqs);

    for (auto ctx : ctxs) {
        EXPECT_EQ(true, data_validate(ctx));
        data_fini(ctx);
    }
}

INSTANTIATE_TEST_CASE_P(
    , test_alltoall_1,
    ::testing::Combine(
        PREDEFINED_DTYPES,
#ifdef HAVE_CUDA
        ::testing::Values(UCC_MEMORY_TYPE_HOST, UCC_MEMORY_TYPE_CUDA,
                          UCC_MEMORY_TYPE_CUDA_MANAGED),
#else
        ::testing::Values(UCC_MEMORY_TYPE_HOST),
#endif
        ::testing::Values(/*TEST_INPLACE,*/ TEST_NO_INPLACE),
        ::testing::Values(1,3,8192))); // count

static int a2a_fail_progress_calls;

/* Fails the task at its second progress call, after its post returned */
static void a2a_fail_progress(ucc_coll_task_t *task)
{
    if (a2a_fail_progress_calls++ > 0) {
        task->status = UCC_ERR_NO_MESSAGE;
    }
}

/* Onesided alltoall: a rank whose alltoall fails still runs the trailing
   barrier, so it completes (with the error) only after its peers stop
   writing into its buffers */
UCC_TEST_F(test_alltoall, onesided_error_barrier)
{
    const int                   n     = 4;
    const size_t                count = 8;
    UccJob                     *job   = new UccJob(
        n, UccJob::UCC_JOB_CTX_GLOBAL_ONESIDED,
        {{"UCC_TL_UCP_TUNE", "alltoall:0-inf:@onesided:inf"}});
    std::vector<int>            ranks = {0, 1, 2, 3};
    UccTeam_h                   team  = job->create_team(ranks, true, true,
                                                         true);
    std::vector<ucc_coll_req_h> reqs(n);
    std::vector<ucc_status_t>   st(n, UCC_INPROGRESS);
    UccCollCtxVec               ctxs;
    ucc_schedule_t             *s;
    int                         pending;

    set_inplace(TEST_NO_INPLACE);
    data_init(n, UCC_DT_INT32, count, ctxs, team, false);
    for (int r = 0; r < n; r++) {
        ASSERT_EQ(UCC_OK, ucc_collective_init(ctxs[r]->args, &reqs[r],
                                              team->procs[r].team));
        s = ucc_derived_of(reqs[r], ucc_schedule_t);
        ASSERT_TRUE(s->super.flags & UCC_COLL_TASK_FLAG_IS_SCHEDULE);
        ASSERT_EQ(2u, s->n_tasks);
        EXPECT_TRUE(s->tasks[1]->flags & UCC_COLL_TASK_FLAG_RUN_ON_ERROR)
            << "rank " << r << ": the barrier must run on error";
    }
    /* rank 0's alltoall fails in progress, before any put */
    a2a_fail_progress_calls = 0;
    s                       = ucc_derived_of(reqs[0], ucc_schedule_t);
    s->tasks[0]->progress   = a2a_fail_progress;
    /* peers post later, so their puts and barrier come after rank 0 failed */
    ASSERT_EQ(UCC_OK, ucc_collective_post(reqs[0]));
    for (int i = 0; i < 1000; i++) {
        ucc_context_progress(team->procs[0].p->ctx_h);
    }
    EXPECT_EQ(UCC_INPROGRESS, ucc_collective_test(reqs[0]))
        << "rank 0 completed before its peers joined the barrier";
    for (int r = 1; r < n; r++) {
        ASSERT_EQ(UCC_OK, ucc_collective_post(reqs[r]));
    }
    pending = n;
    for (int i = 0; i < 100000 && pending; i++) {
        pending = 0;
        for (int r = 0; r < n; r++) {
            ucc_context_progress(team->procs[r].p->ctx_h);
            if (st[r] == UCC_INPROGRESS) {
                st[r] = ucc_collective_test(reqs[r]);
            }
            pending += (st[r] == UCC_INPROGRESS);
        }
    }
    if (pending) {
        /* peers wait in the barrier rank 0 never joined: leak the job */
        new UccTeam_h(team);
        FAIL() << pending << " ranks never complete";
    }
    EXPECT_EQ(UCC_ERR_NO_MESSAGE, st[0]);
    for (int r = 1; r < n; r++) {
        EXPECT_EQ(UCC_OK, st[r]) << "rank " << r;
    }
    for (int r = 0; r < n; r++) {
        EXPECT_EQ(UCC_OK, ucc_collective_finalize(reqs[r]));
    }
    data_fini_onesided(ctxs);
    team.reset();
    delete job;
}
