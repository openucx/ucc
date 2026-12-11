#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See file LICENSE for terms.
#

AC_DEFUN([CHECK_CLS],[
    AC_ARG_WITH([cls],
        [AS_HELP_STRING([--with-cls=(cl1,cl2 | all | ^cl1)],
                        [Enable build of CLs (default: all)])],
        [CLS_REQUIRED=${with_cls}], [CLS_REQUIRED=all])
    AS_IF([test "x$with_docs_only" = xyes], CLS_REQUIRED="")
    m4_include([config/m4/cls_list.m4])
])

AC_DEFUN([CHECK_CLS_REQUIRED], [
    cl_name=$1
    AS_IF([ test "$CLS_REQUIRED" = "all" ], [CHECKED_CL_REQUIRED=y],
    [
       CHECKED_CL_REQUIRED=n
       required="y"
       cls_str=${CLS_REQUIRED}
       case ${cls_str} in
          "^"* ) CHECKED_CL_REQUIRED=y
                 required="n"
                 cls_str=${cls_str#^}
                 ;;
       esac
       for c in $(echo ${cls_str} | tr "," " "); do
           AS_IF([ test "$c" = "$cl_name" ], [CHECKED_CL_REQUIRED=$required], [])
       done
    ])
])
