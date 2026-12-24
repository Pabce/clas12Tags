NVCC     ?= nvcc
AR       ?= ar
BUILDDIR ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-detsim/build
HIPO_INC ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-detsim/hipo/hipo4
HIPO_LIB ?= $(BUILDDIR)/libhipo4.a
SHARED   ?= /sps/lbno/pbarham/warp_speed_20261222/shared

NVCCFLAGS = -O3 -std=c++17 \
            -gencode arch=compute_70,code=sm_70 -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_90,code=sm_90 \
            -Xcompiler "-O3 -pthread" \
            -Iinclude -I$(SHARED) -I$(HIPO_INC)

all: $(BUILDDIR)/libcuda_clas12_sim.a $(BUILDDIR)/cuda_clas12_sim

$(BUILDDIR)/clas12_sim_gpu.o: src/clas12_sim_gpu.cu include/clas12_sim_gpu_api.h include/clas12_tables.h include/clas12_matmap_format.h include/clas12_matmap_format_v3.h src/magfield.cuh src/material_map_3d.cuh src/sim_common.cuh src/em_physics.cuh src/physics_kernels.cuh src/calorimeter_shower.cuh src/digitize_kernels.cuh src/cd_transport.cuh src/cd_digitize.cuh src/hadron_neutron.cuh
	$(NVCC) $(NVCCFLAGS) -c src/clas12_sim_gpu.cu -o $@

$(BUILDDIR)/libcuda_clas12_sim.a: $(BUILDDIR)/clas12_sim_gpu.o
	$(AR) rcs $@ $<

$(BUILDDIR)/cuda_clas12_sim: src/main.cu $(BUILDDIR)/libcuda_clas12_sim.a src/hipo_io.hpp include/clas12_sim_gpu_api.h
	$(NVCC) $(NVCCFLAGS) src/main.cu $(BUILDDIR)/libcuda_clas12_sim.a $(HIPO_LIB) -lz -llz4 -lpthread -o $@

clean:
	rm -f $(BUILDDIR)/clas12_sim_gpu.o $(BUILDDIR)/libcuda_clas12_sim.a $(BUILDDIR)/cuda_clas12_sim
