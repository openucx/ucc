/**
 * Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */
#include <common/test.h>
#include <common/test_ucc.h>
#include <vector>

extern "C" {
#include "core/ucc_team.h"
#include "core/ucc_service_coll.h"
}

class test_service_coll {
  public:
    int *                                 array;
    UccTeam_h                             team;
    std::vector<ucc_subset_t>             subsets;
    std::vector<ucc_service_coll_req_t *> reqs;
    test_service_coll(std::vector<int> _subset, UccTeam_h _team)
    {
        team  = _team;
        array = new int[_subset.size()];
        memcpy(array, _subset.data(), sizeof(int) * _subset.size());
        subsets.resize(_subset.size());
        reqs.resize(_subset.size());
        for (auto i = 0; i < _subset.size(); i++) {
            subsets[i].myrank              = i;
            subsets[i].map.type            = UCC_EP_MAP_ARRAY;
            subsets[i].map.array.map       = (void *)array;
            subsets[i].map.array.elem_size = sizeof(int);
            subsets[i].map.ep_num          = _subset.size();
        }
    }
    ~test_service_coll()
    {
        delete[] array;
    }
    void progress()
    {
        for (auto i = 0; i < reqs.size(); i++) {
            ucc_context_progress(team.get()->procs[array[i]].p->ctx_h);
        }
    }
    void wait()
    {
        ucc_status_t status;
        bool         ready;
        do {
            ready = true;
            progress();
            for (auto &r : reqs) {
                status = ucc_service_coll_test(r);
                EXPECT_GE(status, 0);
                if (UCC_INPROGRESS == status) {
                    ready = false;
                }
            }
        } while (!ready);
        for (auto &r : reqs) {
            ucc_service_coll_finalize(r);
        }
    }
};

class test_service_allreduce : public test_service_coll {
    std::vector<std::vector<int>> sbuf;
    std::vector<std::vector<int>> rbuf;

  public:
    test_service_allreduce(std::vector<int> _subset, size_t count,
                           UccTeam_h _team)
        : test_service_coll(_subset, _team)
    {
        sbuf.resize(_subset.size());
        rbuf.resize(_subset.size());
        for (auto i = 0; i < _subset.size(); i++) {
            sbuf[i].resize(count);
            rbuf[i].resize(count);
            for (auto j = 0; j < count; j++) {
                sbuf[i][j] = i + j + 1;
                rbuf[i][j] = 0;
            }
        }
    }
    void start()
    {
        ucc_status_t status;
        for (auto i = 0; i < reqs.size(); i++) {
            auto r = array[i];
            status = ucc_service_allreduce(
                team.get()->procs[r].team, sbuf[i].data(), rbuf[i].data(),
                UCC_DT_INT32, sbuf[i].size(), UCC_OP_SUM, subsets[i], &reqs[i]);
            EXPECT_EQ(UCC_OK, status);
        }
    }
    void check()
    {
        int size = reqs.size();
        for (auto i = 0; i < size; i++) {
            for (auto j = 0; j < sbuf[i].size(); j++) {
                int check = size * (size + 1) / 2 + j * size;
                EXPECT_EQ(check, rbuf[i][j]);
            }
        }
    }
};

class test_scoll_allreduce
    : public ucc::test,
      public ::testing::WithParamInterface<std::vector<int>> {
};

UCC_TEST_P(test_scoll_allreduce, allreduce)
{
    /* Reversed team of size staticUccJobSize - last one in static teawms array */
    auto team = UccJob::getStaticTeams().back();
    ASSERT_EQ(team.get()->procs.size(), 16);
    std::vector<int>       subset = GetParam();
    test_service_allreduce t(subset, 4, team);
    t.start();
    t.wait();
    t.check();
}

INSTANTIATE_TEST_CASE_P(
    , test_scoll_allreduce,
    ::testing::Values(std::vector<int>({1, 0}), std::vector<int>({2, 3}),
                      std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                        12, 13, 14, 15}),
                      std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8}),
                      std::vector<int>({15, 14, 13, 12, 11, 10, 9}),
                      std::vector<int>({0, 2, 4, 6, 8})));

class test_scoll_keyed : public ucc::test {
};

/* Two context scoped allreduces over the same ranks, posted in opposite order
   on the two ranks, do not match each other when their keys differ */
static void scoll_keyed_overlap(uint16_t key0, uint16_t key1)
{
    UccJob                 job(2, UccJob::UCC_JOB_CTX_GLOBAL);
    UccTeam_h              team   = job.create_team(2);
    int                    map[2] = {0, 1};
    const uint16_t         key[2] = {key0, key1};
    int32_t                sbuf[2][2], rbuf[2][2];
    ucc_service_coll_req_t *req[2][2];
    ucc_subset_t           subset;
    ucc_context_t         *ctx;
    int                    r, c, n, pending;

    for (r = 0; r < 2; r++) {
        ctx = (ucc_context_t *)team->procs[r].p->ctx_h;
        ASSERT_NE(nullptr, ctx->service_team);
        subset.myrank              = r;
        subset.map.type            = UCC_EP_MAP_ARRAY;
        subset.map.array.map       = (void *)map;
        subset.map.array.elem_size = sizeof(int);
        subset.map.ep_num          = 2;
        for (n = 0; n < 2; n++) {
            c          = (r == 0) ? n : 1 - n;
            sbuf[r][c] = (c == 0) ? 1 + r : 100 + 10 * r;
            rbuf[r][c] = 0;
            ASSERT_EQ(UCC_OK, ucc_service_allreduce_ctx(
                                  team->procs[r].team, &sbuf[r][c], &rbuf[r][c],
                                  UCC_DT_INT32, 1, UCC_OP_SUM, subset, key[c],
                                  &req[r][c]));
        }
    }
    pending = 4;
    for (n = 0; n < 100000 && pending > 0; n++) {
        pending = 0;
        for (r = 0; r < 2; r++) {
            ucc_context_progress(team->procs[r].p->ctx_h);
            for (c = 0; c < 2; c++) {
                pending += (UCC_INPROGRESS ==
                            ucc_collective_test(&req[r][c]->task->super));
            }
        }
    }
    ASSERT_EQ(0, pending);
    for (r = 0; r < 2; r++) {
        EXPECT_EQ(3, rbuf[r][0]);
        EXPECT_EQ(210, rbuf[r][1]);
        for (c = 0; c < 2; c++) {
            EXPECT_EQ(UCC_OK, ucc_service_coll_finalize(req[r][c]));
        }
    }
}

UCC_TEST_F(test_scoll_keyed, overlapping_posts)
{
    scoll_keyed_overlap(5, 6);
}

/* Key 0 is a key of its own: it does not share the tag of an unkeyed post */
UCC_TEST_F(test_scoll_keyed, key_zero_is_a_key)
{
    scoll_keyed_overlap(0, UCC_SERVICE_COLL_KEY_NONE);
}

class test_service_allgather : public test_service_coll {
    std::vector<std::vector<int>> sbuf;
    std::vector<std::vector<int>> rbuf;

  public:
    test_service_allgather(std::vector<int> _subset, size_t count,
                           UccTeam_h _team)
        : test_service_coll(_subset, _team)
    {
        sbuf.resize(_subset.size());
        rbuf.resize(_subset.size());
        for (auto i = 0; i < _subset.size(); i++) {
            sbuf[i].resize(count);
            rbuf[i].resize(count * _subset.size());
            for (auto j = 0; j < count; j++) {
                sbuf[i][j] = i + j + 1;
            }
            for (auto j = 0; j < count * _subset.size(); j++) {
                rbuf[i][j] = 0;
            }
        }
    }
    void start()
    {
        ucc_status_t status;
        for (auto i = 0; i < reqs.size(); i++) {
            auto r = array[i];
            status = ucc_service_allgather(
                team.get()->procs[r].team, sbuf[i].data(), rbuf[i].data(),
                sbuf[i].size() * sizeof(int), subsets[i], &reqs[i]);
            EXPECT_EQ(UCC_OK, status);
        }
    }
    void check()
    {
        int size  = reqs.size();
        int count = sbuf[0].size();
        for (auto i = 0; i < size; i++) {
            for (auto j = 0; j < rbuf[i].size(); j++) {
                int check = (j % count) + 1 + (j / count);
                EXPECT_EQ(check, rbuf[i][j]);
            }
        }
    }
};

class test_scoll_allgather
    : public ucc::test,
      public ::testing::WithParamInterface<std::vector<int>> {
};

UCC_TEST_P(test_scoll_allgather, allgather)
{
    /* Reversed team of size staticUccJobSize - last one in static teawms array */
    auto team = UccJob::getStaticTeams().back();
    ASSERT_EQ(team.get()->procs.size(), 16);
    std::vector<int>       subset = GetParam();
    test_service_allgather t(subset, 4, team);
    t.start();
    t.wait();
    t.check();
}

INSTANTIATE_TEST_CASE_P(
    , test_scoll_allgather,
    ::testing::Values(std::vector<int>({1, 0}), std::vector<int>({2, 3}),
                      std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                        12, 13, 14, 15}),
                      std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7, 8}),
                      std::vector<int>({15, 14, 13, 12, 11, 10, 9}),
                      std::vector<int>({0, 2, 4, 6, 8})));
