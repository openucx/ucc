/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "common/test_ucc.h"
#include "utils/ucc_log.h"

/* TL/UCP can not average integers: every algorithm must reject it instead of
   returning a truncated result with UCC_OK */
class test_int_avg : public ucc::test,
                     public ::testing::WithParamInterface<
                         std::tuple<ucc_coll_type_t, std::string>> {};

UCC_TEST_P(test_int_avg, not_supported)
{
    const int             n     = 4;
    const size_t          block = 16;
    const ucc_coll_type_t coll  = std::get<0>(GetParam());
    const std::string     tune  = std::get<1>(GetParam());
    std::vector<uint64_t> src(2 * n * block), dst(2 * n * block);
    std::vector<uint32_t> counts(n, block), displs(n);

    for (int r = 0; r < n; r++) {
        displs[r] = r * block;
    }
    for (auto pre_op : {"y", "n"}) {
        ucc_job_env_t env = {{"UCC_TL_UCP_REDUCE_AVG_PRE_OP", pre_op}};

        if (!tune.empty()) {
            env.push_back({"UCC_TL_UCP_TUNE", tune});
        }
        UccJob    job(n, UccJob::UCC_JOB_CTX_GLOBAL, env);
        UccTeam_h team = job.create_team(n);

        for (auto dt :
             {UCC_DT_INT8,
              UCC_DT_INT16,
              UCC_DT_INT32,
              UCC_DT_INT64,
              UCC_DT_INT128,
              UCC_DT_UINT8,
              UCC_DT_UINT16,
              UCC_DT_UINT32,
              UCC_DT_UINT64,
              UCC_DT_UINT128}) {
            for (int r = 0; r < n; r++) {
                ucc_coll_args_t args = {};
                ucc_coll_req_h  req;
                ucc_status_t    status;

                args.coll_type         = coll;
                args.op                = UCC_OP_AVG;
                args.src.info.buffer   = src.data();
                args.src.info.count    = n * block;
                args.src.info.datatype = dt;
                args.src.info.mem_type = UCC_MEMORY_TYPE_HOST;
                if (coll == UCC_COLL_TYPE_REDUCE_SCATTERV) {
                    args.dst.info_v.buffer = dst.data();
                    args.dst.info_v.counts = (ucc_count_t *)counts.data();
                    args.dst.info_v.displacements = (ucc_aint_t *)displs.data();
                    args.dst.info_v.datatype      = dt;
                    args.dst.info_v.mem_type      = UCC_MEMORY_TYPE_HOST;
                } else if (coll != UCC_COLL_TYPE_REDUCE || r == 0) {
                    args.dst.info        = args.src.info;
                    args.dst.info.buffer = dst.data();
                    if (coll == UCC_COLL_TYPE_REDUCE_SCATTER) {
                        args.dst.info.count = block;
                    }
                }
                status = ucc_collective_init(&args, &req, team->procs[r].team);
                EXPECT_EQ(UCC_ERR_NOT_SUPPORTED, status)
                    << ucc_datatype_str(dt) << " rank " << r << " pre_op "
                    << pre_op;
                if (status == UCC_OK) {
                    ucc_collective_finalize(req);
                }
            }
        }
    }
}

#define INT_AVG(_coll, _tune) std::make_tuple(UCC_COLL_TYPE_##_coll, _tune)

INSTANTIATE_TEST_CASE_P(
    , test_int_avg,
    ::testing::Values(
        INT_AVG(ALLREDUCE, ""), INT_AVG(ALLREDUCE, "allreduce:@knomial:inf"),
        INT_AVG(ALLREDUCE, "allreduce:@sra_knomial:inf"),
        INT_AVG(ALLREDUCE, "allreduce:@dbt:inf"),
        INT_AVG(ALLREDUCE, "allreduce:@ring:inf"), INT_AVG(REDUCE, ""),
        INT_AVG(REDUCE, "reduce:@knomial:inf"),
        INT_AVG(REDUCE, "reduce:@dbt:inf"), INT_AVG(REDUCE, "reduce:@srg:inf"),
        INT_AVG(REDUCE_SCATTER, ""),
        INT_AVG(REDUCE_SCATTER, "reduce_scatter:@knomial:inf"),
        INT_AVG(REDUCE_SCATTER, "reduce_scatter:@ring:inf"),
        INT_AVG(REDUCE_SCATTERV, ""),
        INT_AVG(REDUCE_SCATTERV, "reduce_scatterv:@ring:inf")));
