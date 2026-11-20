# barney_bench: renders the procedural test scenes (scene.h) through ANARI and
# prints "RESULT ... : <ms> ms/frame". Binaries go to $(ROOT)/bench.
ROOT    ?= $(abspath ../../..)
INSTALL := $(ROOT)/install
OUTDIR  := $(ROOT)/bench
MPICXX  ?= mpicxx

all: $(OUTDIR)/barney_bench

$(OUTDIR)/barney_bench: barney_bench.cpp scene.h
	mkdir -p $(OUTDIR)
	g++ -O2 -std=c++17 $< -I$(INSTALL)/include -L$(INSTALL)/lib -lanari -Wl,-rpath,$(INSTALL)/lib -o $@

# data-parallel MPI variant (one data group per rank), built with the system mpicxx
mpi_sys: $(OUTDIR)/barney_bench_mpi_sys
$(OUTDIR)/barney_bench_mpi_sys: barney_bench.cpp scene.h
	mkdir -p $(OUTDIR)
	$(MPICXX) -O2 -std=c++17 -DTCRT_MPI $< -I$(INSTALL)/include -L$(INSTALL)/lib -lanari -Wl,-rpath,$(INSTALL)/lib -o $@

.PHONY: all mpi_sys
