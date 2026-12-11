#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#

cl_doca_urom_enabled=n
CHECK_CLS_REQUIRED(["doca_urom"])
AS_IF([test "$CHECKED_CL_REQUIRED" = "y" && test "x$doca_urom_happy" = "xyes"],
[
    cl_modules="${cl_modules}:doca_urom"
    cl_doca_urom_enabled=y
], [])

AM_CONDITIONAL([CL_DOCA_UROM_ENABLED], [test "$cl_doca_urom_enabled" = "y"])
AC_CONFIG_FILES([src/components/cl/doca_urom/Makefile])
