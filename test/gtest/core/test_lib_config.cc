/**
 * Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * See file LICENSE for terms.
 */

#include <common/test_ucc.h>

class test_lib_config : public ucc::test {
};

UCC_TEST_F(test_lib_config, read_release)
{
    ucc_lib_config_h cfg;
    EXPECT_EQ(UCC_OK, ucc_lib_config_read(NULL, NULL, &cfg));
    ucc_lib_config_release(cfg);
}

UCC_TEST_F(test_lib_config, print)
{
    ucc_lib_config_h cfg;
    unsigned         flags;
    testing::internal::CaptureStdout();
    EXPECT_EQ(UCC_OK, ucc_lib_config_read(NULL, NULL, &cfg));
    flags = UCC_CONFIG_PRINT_CONFIG | UCC_CONFIG_PRINT_HEADER |
            UCC_CONFIG_PRINT_DOC | UCC_CONFIG_PRINT_HIDDEN;
    ucc_lib_config_print(cfg, stdout, "TEST_TITLE",
                         (ucc_config_print_flags_t)flags);
    ucc_lib_config_release(cfg);
    std::string output = testing::internal::GetCapturedStdout();
    EXPECT_NE(std::string::npos, output.find("# TEST_TITLE"));
    EXPECT_NE(std::string::npos, output.find("UCC_CLS="));
}

UCC_TEST_F(test_lib_config, modify)
{
    ucc_lib_config_h cfg;
    unsigned         flags;
    testing::internal::CaptureStdout();
    EXPECT_EQ(UCC_OK, ucc_lib_config_read(NULL, NULL, &cfg));

    /* modify known field to expected value */
    EXPECT_EQ(UCC_OK, ucc_lib_config_modify(cfg, "CLS", "basic"));
    flags = UCC_CONFIG_PRINT_CONFIG;
    ucc_lib_config_print(cfg, stdout, "", (ucc_config_print_flags_t)flags);
    std::string output = testing::internal::GetCapturedStdout();
    EXPECT_NE(std::string::npos, output.find("UCC_CLS=basic"));

    /* unknown CL names are accepted by config and rejected by ucc_init */
    EXPECT_EQ(UCC_OK, ucc_lib_config_modify(cfg, "CLS", "_unknown_cl"));

    /* modify uknown field */
    EXPECT_NE(UCC_OK,
              ucc_lib_config_modify(cfg, "_UNKNOWN_FIELD", "_unknown_value"));
    ucc_lib_config_release(cfg);
}

UCC_TEST_F(test_lib_config, unknown_cl)
{
    ucc_lib_config_h cfg;
    ucc_lib_h        lib;
    ucc_lib_params_t params = {};

    params.mask             = UCC_LIB_PARAM_FIELD_THREAD_MODE;
    params.thread_mode      = UCC_THREAD_SINGLE;
    EXPECT_EQ(UCC_OK, ucc_lib_config_read(NULL, NULL, &cfg));
    EXPECT_EQ(UCC_OK, ucc_lib_config_modify(cfg, "CLS", "_unknown_cl"));
    EXPECT_NE(UCC_OK, ucc_init(&params, cfg, &lib));
    ucc_lib_config_release(cfg);
}
