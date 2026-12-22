/**
 * Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include "config.h"
#include "test_tl_mlx5.h"
#include <chrono>

test_tl_mlx5::test_tl_mlx5()
{
    tl_mlx5_so_handle     = NULL;
    ctx                   = NULL;
    pd                    = NULL;
    cq                    = NULL;
}

void test_tl_mlx5::SetUp()
{
    char *       devname = NULL;
    ucc_status_t status;

    ASSERT_EQ(UCC_OK, ucc_constructor());
    ucc_strncpy_safe(lib.log_component.name, "GTEST_MLX5",
                     sizeof(lib.log_component.name));
    lib.log_component.log_level = UCC_LOG_LEVEL_ERROR;

    std::string path =
        std::string(ucc_global_config.component_path) + "/libucc_tl_mlx5.so";
    tl_mlx5_so_handle = dlopen(path.c_str(), RTLD_NOW);
    if (!tl_mlx5_so_handle) {
        GTEST_SKIP() << "cannot open ucc_tl_mlx5 library" ;
    }

    create_ibv_ctx = (ucc_tl_mlx5_create_ibv_ctx_fn_t)dlsym(
        tl_mlx5_so_handle, "ucc_tl_mlx5_create_ibv_ctx");
    ASSERT_EQ(nullptr, dlerror());

    get_active_port = (ucc_tl_mlx5_get_active_port_fn_t)dlsym(
        tl_mlx5_so_handle, "ucc_tl_mlx5_get_active_port");
    ASSERT_EQ(nullptr, dlerror());

    status = create_ibv_ctx(&devname, &ctx, &lib);
    if (UCC_OK != status) {
        GTEST_SKIP() << "no ib devices";
    }
    port = get_active_port(ctx);
    ASSERT_GE(port, 0);

    ASSERT_EQ(ibv_query_port(ctx, port, &port_attr), 0);

    pd = ibv_alloc_pd(ctx);
    ASSERT_NE(nullptr, pd);

    cq = ibv_create_cq(ctx, 8, NULL, NULL, 0);
    ASSERT_NE(nullptr, cq);
}

test_tl_mlx5::~test_tl_mlx5()
{
    if (cq) {
        ibv_destroy_cq(cq);
    }
    if (pd) {
        ibv_dealloc_pd(pd);
    }
    if (ctx) {
        ibv_close_device(ctx);
    }
    if (tl_mlx5_so_handle) {
        dlclose(tl_mlx5_so_handle);
    }
}

#ifdef HAVE_UCX
// Exercise the recovery path over UCP without requiring a multicast device.
TEST(test_mlx5_mcast, subgroup_recovery)
{
    using context_t    = ucc_tl_mlx5_mcast_oob_p2p_context_t;
    using completion_t = ucc_tl_mlx5_mcast_p2p_completion_obj_t;
    using clock        = std::chrono::steady_clock;

    ASSERT_EQ(UCC_OK, ucc_constructor());
    std::string path = std::string(ucc_global_config.component_path) +
                       "/libucc_tl_mlx5.so";
    std::shared_ptr<void> handle(dlopen(path.c_str(), RTLD_NOW), [](void *h) {
        if (h) {
            dlclose(h);
        }
    });
    if (!handle) {
        GTEST_SKIP() << "cannot open TL/MLX5";
    }
    auto send = reinterpret_cast<ucc_tl_mlx5_mcast_p2p_send_nb_fn_t>(
        dlsym(handle.get(), "ucc_tl_mlx5_mcast_p2p_send_nb"));
    auto recv = reinterpret_cast<ucc_tl_mlx5_mcast_p2p_recv_nb_fn_t>(
        dlsym(handle.get(), "ucc_tl_mlx5_mcast_p2p_recv_nb"));
    ASSERT_NE(nullptr, send);
    ASSERT_NE(nullptr, recv);

    UccJob job(
        4,
        UccJob::UCC_JOB_CTX_GLOBAL,
        {{"UCC_TLS", "ucp"}, {"UCC_CLS", "basic,hier"}});
    auto           team      = job.create_team(4);
    ucc_base_lib_t lib       = {};
    context_t      ctx[2][2] = {};
    completion_t   done[4]   = {};
    int            sent[] = {17, 42}, received[2] = {};

    for (auto &c : done) {
        c.compl_cb = [](completion_t *obj) {
            obj->data[0]++;
            obj->req = nullptr; // Simulate immediate pool reuse.
            return 0;
        };
    }

    // Both messages travel from parent rank 2 to 0. The sender is rank 1
    // in the strided subgroup. Reverse the sends to expose cross-matching.
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            auto &c             = ctx[i][j];
            c.base_team         = team->procs[2 * j].team;
            c.lib               = &lib;
            c.p2p_tag           = i;
            c.subset.map.type   = i ? UCC_EP_MAP_STRIDED : UCC_EP_MAP_FULL;
            c.subset.map.ep_num = i ? 2 : 4;
            c.subset.map.strided.stride = 2;
            c.subset.myrank             = i ? j : 2 * j;
        }
        auto st = recv(
            &received[i],
            sizeof(int),
            i ? 1 : 2,
            UCC_MEMORY_TYPE_HOST,
            &ctx[i][0],
            &done[i]);
        ASSERT_EQ(UCC_OK, st);
    }
    for (int i = 1; i >= 0; --i) {
        auto st = send(
            &sent[i],
            sizeof(int),
            0,
            UCC_MEMORY_TYPE_HOST,
            &ctx[i][1],
            &done[i + 2]);
        ASSERT_EQ(UCC_OK, st);
    }
    auto deadline = clock::now() + std::chrono::seconds(5);
    for (auto &c : done) {
        while (!c.data[0] && clock::now() < deadline) {
            team->progress();
        }
        ASSERT_EQ(1u, c.data[0]);
    }
    EXPECT_EQ(sent[0], received[0]);
    EXPECT_EQ(sent[1], received[1]);
}
#endif
