#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#

cl_hier_enabled=n
CHECK_CLS_REQUIRED(["hier"])
AS_IF([test "$CHECKED_CL_REQUIRED" = "y"],
[
    cl_modules="${cl_modules}:hier"
    cl_hier_enabled=y
], [])

AM_CONDITIONAL([CL_HIER_ENABLED], [test "$cl_hier_enabled" = "y"])
AC_CONFIG_FILES([src/components/cl/hier/Makefile])
