# leman-tsunami CUDA solver
# targets:
#   make            -> swe_cuda      (fp64, -O3, fast math allowed to fuse)
#   make compare    -> swe_cuda_cmp  (fp64, -fmad=false: bit-close to swe_ref)
#   make float      -> swe_cuda_f32  (fp32 benchmark build)
# CUDA 12.4, V100 (sm_70) + P100 (sm_60)

NVCC    ?= nvcc
ARCH    := -gencode arch=compute_60,code=sm_60 -gencode arch=compute_70,code=sm_70
CXXSTD  := -std=c++14

all: swe_cuda

swe_cuda: solver.cu
	$(NVCC) $(CXXSTD) -O3 $(ARCH) -o $@ $<

compare: swe_cuda_cmp
swe_cuda_cmp: solver.cu
	$(NVCC) $(CXXSTD) -O2 -fmad=false $(ARCH) -o $@ $<

float: swe_cuda_f32
swe_cuda_f32: solver.cu
	$(NVCC) $(CXXSTD) -O3 -DUSE_FLOAT $(ARCH) -o $@ $<

clean:
	rm -f swe_cuda swe_cuda_cmp swe_cuda_f32

.PHONY: all compare float clean
