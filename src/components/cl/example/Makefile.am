#
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#

if CL_EXAMPLE_ENABLED
sources =              \
	cl_example.h         \
	cl_example.c         \
	cl_example_lib.c     \
	cl_example_context.c \
	cl_example_team.c    \
	cl_example_coll.c

module_LTLIBRARIES          = libucc_cl_example.la
libucc_cl_example_la_SOURCES  = $(sources)
libucc_cl_example_la_CPPFLAGS = $(AM_CPPFLAGS) $(BASE_CPPFLAGS)
libucc_cl_example_la_CFLAGS   = $(BASE_CFLAGS)
libucc_cl_example_la_LDFLAGS  = -version-info $(SOVERSION) --as-needed
libucc_cl_example_la_LIBADD   = $(UCC_TOP_BUILDDIR)/src/libucc.la

include $(top_srcdir)/config/module.am

endif
