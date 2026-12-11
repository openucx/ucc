#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#

cl_basic_enabled=n
CHECK_CLS_REQUIRED(["basic"])
AS_IF([test "$CHECKED_CL_REQUIRED" = "y"],
[
    cl_modules="${cl_modules}:basic"
    cl_basic_enabled=y
], [])

AM_CONDITIONAL([CL_BASIC_ENABLED], [test "$cl_basic_enabled" = "y"])
AC_CONFIG_FILES([src/components/cl/basic/Makefile])
