#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#

cl_example_enabled=n
CHECK_CLS_REQUIRED(["example"])
AS_IF([test "$CHECKED_CL_REQUIRED" = "y"],
[
    cl_modules="${cl_modules}:example"
    cl_example_enabled=y
], [])

AM_CONDITIONAL([CL_EXAMPLE_ENABLED], [test "$cl_example_enabled" = "y"])
AC_CONFIG_FILES([src/components/cl/example/Makefile])
