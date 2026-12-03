/**
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */
#include "common/test_ucc.h"
extern "C" {
#include "core/ucc_team.h"
}

class test_team_id_pool : public ucc::test {
};

/* Team-id pool bit helpers must be exact inverses at word boundaries. */
UCC_TEST_F(test_team_id_pool, bit_boundaries)
{
    const int ids[] = {1, 63, 64, 65, 127, 128, 129, 191, 192};

    for (size_t k = 0; k < sizeof(ids) / sizeof(ids[0]); k++) {
        int      id      = ids[k];
        uint64_t pool[4] = {0, 0, 0, 0}; /* covers ids 1..256 */

        ucc_team_id_pool_set_bit(pool, id);

        int set_words = 0;
        for (int w = 0; w < 4; w++) {
            if (pool[w]) {
                set_words++;
            }
        }
        EXPECT_EQ(1, set_words) << "id " << id << " set bits in multiple words";

        int found = 0, pos = 0;
        for (int w = 0; w < 4; w++) {
            if ((pos = ucc_team_id_pool_ffs_clear(&pool[w])) > 0) {
                found = w * 64 + pos;
                break;
            }
        }
        EXPECT_EQ(id, found)
            << "released id " << id << " re-scanned as " << found;

        for (int w = 0; w < 4; w++) {
            EXPECT_EQ((uint64_t)0, pool[w])
                << "id " << id << " left residue in word " << w;
        }
    }
}

static uint64_t id_pool_rank_cb(uint64_t ep, void *cb_ctx)
{
    return ep;
}

static ucc_status_t id_pool_destroy(UccJob &job, ucc_team_h team)
{
    ucc_status_t status;

    while (UCC_INPROGRESS == (status = ucc_team_destroy(team))) {
        for (auto &p : job.procs) {
            ucc_context_progress(p->ctx_h);
        }
    }
    return status;
}

/* An id freed on one rank while its id allreduce is in flight must not give
   the members of the new team different ids. */
UCC_TEST_F(test_team_id_pool, release_during_alloc_keeps_ids_equal)
{
    UccJob            job(2, UccJob::UCC_JOB_CTX_GLOBAL,
                          {ucc_env_var_t("UCC_TEAM_CACHE_ENABLE", "n")});
    UccTeam_h         q    = job.create_team(2, true);
    ucc_team_h        p[2] = {NULL, NULL};
    ucc_team_params_t params;
    ucc_status_t      status;
    int               i, done;

    /* Rank 1 frees the id of q before the new create, rank 0 during it */
    ASSERT_EQ(UCC_OK, id_pool_destroy(job, q->procs[1].team));
    q->procs[1].team = NULL;

    params.mask             = UCC_TEAM_PARAM_FIELD_EP |
                              UCC_TEAM_PARAM_FIELD_EP_RANGE |
                              UCC_TEAM_PARAM_FIELD_EP_MAP;
    params.ep_range         = UCC_COLLECTIVE_EP_RANGE_CONTIG;
    params.ep_map.type      = UCC_EP_MAP_CB;
    params.ep_map.ep_num    = 2;
    params.ep_map.cb.cb     = id_pool_rank_cb;
    params.ep_map.cb.cb_ctx = NULL;
    for (i = 0; i < 2; i++) {
        params.ep = i;
        ASSERT_EQ(UCC_OK, ucc_team_create_post(&job.procs[i]->ctx_h, 1,
                                               &params, &p[i]));
    }
    /* Rank 0 has sent its pool words, rank 1 has not posted yet */
    ASSERT_EQ(UCC_INPROGRESS, ucc_team_create_test(p[0]));
    ASSERT_NE(nullptr, p[0]->sreq);

    ASSERT_EQ(UCC_OK, id_pool_destroy(job, q->procs[0].team));
    q->procs[0].team = NULL;

    do {
        done = 1;
        for (i = 0; i < 2; i++) {
            ucc_context_progress(job.procs[i]->ctx_h);
            status = ucc_team_create_test(p[i]);
            ASSERT_GE(status, 0);
            if (UCC_INPROGRESS == status) {
                done = 0;
            }
        }
    } while (!done);

    EXPECT_EQ(p[0]->id, p[1]->id);
    for (i = 0; i < 2; i++) {
        EXPECT_EQ(UCC_OK, id_pool_destroy(job, p[i]));
    }
}
