# Add custom options to Makefile.local rather than editing this file.
-include $(abspath $(lastword ${MAKEFILE_LIST})).local

PREFIX ?= /usr/local
INSTALL ?= install

# GNU Make's ifdef considers command-line values such as FOO=0 to be enabled.
# Accept the conventional explicit disable form before evaluating feature flags.
ifeq ($(strip $(LLAMA_CUBLAS)),0)
override undefine LLAMA_CUBLAS
endif
ifeq ($(strip $(LLAMA_HIPBLAS)),0)
override undefine LLAMA_HIPBLAS
endif
# Keep cleanup available even when both flags came from the environment or
# Makefile.local; neither backend is needed to remove their shared objects.
ifeq ($(strip $(MAKECMDGOALS)),clean)
override undefine LLAMA_CUBLAS
override undefine LLAMA_HIPBLAS
else
ifneq ($(and $(LLAMA_CUBLAS),$(LLAMA_HIPBLAS)),)
$(error LLAMA_CUBLAS and LLAMA_HIPBLAS share object files; enable only one and run make clean when switching backends)
endif
endif

.PHONY: install finishedmsg tinylibwebp tinylibwebp-smoke koboldcpp_default_backend koboldcpp_common koboldcpp_vulkan_shaders

default: koboldcpp_default koboldcpp_failsafe koboldcpp_noavx2 koboldcpp_vulkan_failsafe koboldcpp_cublas koboldcpp_hipblas koboldcpp_vulkan koboldcpp_vulkan_noavx2 finishedmsg
tools: quantize_gpt2 quantize_gptj quantize_gguf quantize_neox quantize_mpt ttsmain whispermain sdmain gguf-split

ifndef UNAME_S
UNAME_S := $(shell uname -s)
endif

ifndef UNAME_P
UNAME_P := $(shell uname -p)
endif

ifndef UNAME_M
UNAME_M := $(shell uname -m)
endif

ifndef UNAME_O
UNAME_O := $(shell uname -o)
endif

ifneq ($(shell grep -e "Arch Linux" -e "ID_LIKE=arch" /etc/os-release 2>/dev/null),)
ARCH_ADD = -lcblas
endif


# Mac OS + Arm can report x86_64
# ref: https://github.com/ggerganov/whisper.cpp/issues/66#issuecomment-1282546789
ifeq ($(UNAME_S),Darwin)
ifneq ($(UNAME_P),arm)
SYSCTL_M := $(shell sysctl -n hw.optional.arm64 2>/dev/null)
ifeq ($(SYSCTL_M),1)
# UNAME_P := arm
# UNAME_M := arm64
warn := $(warning Your arch is announced as x86_64, but it seems to actually be ARM64. Not fixing that can lead to bad performance. For more info see: https://github.com/ggerganov/whisper.cpp/issues/66\#issuecomment-1282546789)
endif
endif
endif

#
# Compile flags
#

# keep standard at C11 and C++17
CFLAGS =
CXXFLAGS =
ifdef KCPP_DEBUG
CFLAGS = -g -O0
CXXFLAGS = -g -O0
endif
ifdef KCPP_SANITIZE
CFLAGS += -fsanitize=undefined -fsanitize-undefined-trap-on-error
CXXFLAGS += -fsanitize=undefined -fsanitize-undefined-trap-on-error
endif
CFLAGS   += -I. -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -Iinclude -Isrc -I./common -I./vendor -I./vendor/stb -I./include -I./otherarch -I./otherarch/tools -I./tools/mtmd -I./otherarch/sdcpp -I./otherarch/ttscpp/include -I./otherarch/ttscpp/src -I./otherarch/qwen3tts -I./otherarch/audiocpp/upstream/external/libyaml/include -I./otherarch/sdcpp/thirdparty -I./include/vulkan -O3 -fno-finite-math-only -std=c11 -fPIC -DLOG_DISABLE_LOGS -D_GNU_SOURCE -DGGML_USE_CPU -DGGML_USE_CPU_REPACK -DGGML_USE_RPC
CXXFLAGS += -I. -I./kcpp_src -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -Iinclude -Isrc -I./common -I./vendor -I./vendor/stb -I./include -I./otherarch -I./otherarch/tools -I./tools/mtmd -I./otherarch/sdcpp -I./otherarch/ttscpp/include -I./otherarch/ttscpp/src -I./otherarch/qwen3tts -I./otherarch/audiocpp/compat -I./otherarch/audiocpp/upstream/include -I./otherarch/audiocpp/upstream/generated -I./otherarch/audiocpp/upstream/external/cJSON -I./otherarch/audiocpp/upstream/external/llama_tokenizer -I./otherarch/audiocpp/upstream/external/libyaml/include -I./otherarch/audiocpp/upstream/external/sentencepiece -I./otherarch/audiocpp/upstream/external/sentencepiece/src -I./otherarch/audiocpp/upstream/external/sentencepiece/src/builtin_pb -I./otherarch/audiocpp/upstream/external/sentencepiece/third_party -I./otherarch/audiocpp/upstream/external/sentencepiece/third_party/protobuf-lite -I./otherarch/sdcpp/thirdparty -I./include/vulkan -O3 -fno-finite-math-only -std=c++17 -fPIC -DLOG_DISABLE_LOGS -D_GNU_SOURCE -DGGML_USE_CPU -DGGML_USE_CPU_REPACK -DGGML_USE_RPC

ifndef KCPP_DEBUG
CFLAGS += -DNDEBUG -s
CXXFLAGS += -DNDEBUG -s
endif
ifdef LLAMA_NO_LLAMAFILE
GGML_NO_LLAMAFILE := 1
endif
ifndef GGML_NO_LLAMAFILE
CFLAGS += -DGGML_USE_LLAMAFILE
CXXFLAGS += -DGGML_USE_LLAMAFILE
endif

#lets try enabling everything
CFLAGS   += -pthread -Wno-deprecated -Wno-deprecated-declarations -Wno-unused-variable -Wno-unused-value
CXXFLAGS += -pthread -Wno-multichar -Wno-write-strings -Wno-deprecated -Wno-deprecated-declarations -Wno-unused-variable -Wno-unused-value

LDFLAGS  =

ifdef USE_LLGUIDANCE
CFLAGS += -DLLAMA_USE_LLGUIDANCE
CXXFLAGS += -DLLAMA_USE_LLGUIDANCE
LDFLAGS  += -Lllguidance/target/release -lllguidance
OBJS_FULL += common/llguidance.o
llguidance:
	git clone --depth=1 --branch v1.2.0 https://github.com/guidance-ai/llguidance.git
common/llguidance.o: common/llguidance.cpp llguidance
	cd llguidance && cargo build --release
	$(CXX) $(CXXFLAGS) -Illguidance/target/release -c $< -o $@
endif

FASTCFLAGS = $(subst -O3,-Ofast,$(CFLAGS))
FASTCXXFLAGS = $(subst -O3,-Ofast,$(CXXFLAGS))

# these are used on windows, to build some libraries with extra old device compatibility
SIMPLECFLAGS =
SIMPLERCFLAGS =
FULLCFLAGS =
NONECFLAGS =

# prefer bundled glslc
LLAMA_USE_BUNDLED_GLSLC := 1

VULKAN_FLAGS = -DGGML_USE_VULKAN
ifdef LLAMA_CUBLAS
CUBLAS_FLAGS = -DGGML_USE_CUDA
else
CUBLAS_FLAGS =
endif
CUBLASLD_FLAGS =
CUBLAS_OBJS =

OBJS_FULL += ggml/src/ggml-alloc.o ggml/src/ggml-cpu/ggml-cpu-traits.o ggml/src/ggml-quants.o ggml/src/ggml-cpu/ggml-cpu-quants.o ggml/src/ggml-cpu/kcpp-quantmapper.o ggml/src/ggml-cpu/kcpp-repackmapper.o src/unicode.o common/unicode-common.o src/unicode-data.o ggml/src/ggml-threading.o ggml/src/ggml-cpu/ggml-cpu-cpp.o ggml/src/gguf.o ggml/src/ggml-cpu/llamafile/sgemm.o common/common.o common/common-json.o common/speculative.o src/llama-impl.o common/sampling.o common/budget.o otherarch/kcpputils.o otherarch/kcppllmutils.o tools/mtmd/mtmdaudio.o ggml/src/ggml-rpc/ggml-rpc.o ggml/src/ggml-rpc/transport.o kcpp_src/hash.o
OBJS_SIMPLE += ggml/src/ggml-alloc.o ggml/src/ggml-cpu/ggml-cpu-traits.o ggml/src/ggml-quants_noavx2.o ggml/src/ggml-cpu/ggml-cpu-quants.o ggml/src/ggml-cpu/kcpp-quantmapper_noavx2.o ggml/src/ggml-cpu/kcpp-repackmapper_noavx2.o src/unicode.o common/unicode-common.o src/unicode-data.o ggml/src/ggml-threading.o ggml/src/ggml-cpu/ggml-cpu-cpp.o ggml/src/gguf.o ggml/src/ggml-cpu/llamafile/sgemm_noavx2.o common/common.o common/common-json.o common/speculative.o src/llama-impl.o common/sampling.o common/budget.o otherarch/kcpputils.o otherarch/kcppllmutils.o tools/mtmd/mtmdaudio.o ggml/src/ggml-rpc/ggml-rpc.o ggml/src/ggml-rpc/transport.o kcpp_src/hash.o
OBJS_SIMPLER += ggml/src/ggml-alloc.o ggml/src/ggml-cpu/ggml-cpu-traits.o ggml/src/ggml-quants_noavx1.o ggml/src/ggml-cpu/ggml-cpu-quants.o ggml/src/ggml-cpu/kcpp-quantmapper_noavx1.o ggml/src/ggml-cpu/kcpp-repackmapper_noavx1.o src/unicode.o common/unicode-common.o src/unicode-data.o ggml/src/ggml-threading.o ggml/src/ggml-cpu/ggml-cpu-cpp.o ggml/src/gguf.o ggml/src/ggml-cpu/llamafile/sgemm_noavx1.o common/common.o common/common-json.o common/speculative.o src/llama-impl.o common/sampling.o common/budget.o otherarch/kcpputils.o otherarch/kcppllmutils.o tools/mtmd/mtmdaudio.o ggml/src/ggml-rpc/ggml-rpc.o ggml/src/ggml-rpc/transport.o kcpp_src/hash.o
OBJS_FAILSAFE += ggml/src/ggml-alloc.o ggml/src/ggml-cpu/ggml-cpu-traits.o ggml/src/ggml-quants_failsafe.o ggml/src/ggml-cpu/ggml-cpu-quants.o ggml/src/ggml-cpu/kcpp-quantmapper_failsafe.o ggml/src/ggml-cpu/kcpp-repackmapper_failsafe.o src/unicode.o common/unicode-common.o src/unicode-data.o ggml/src/ggml-threading.o ggml/src/ggml-cpu/ggml-cpu-cpp.o ggml/src/gguf.o ggml/src/ggml-cpu/llamafile/sgemm_failsafe.o common/common.o common/common-json.o common/speculative.o src/llama-impl.o common/sampling.o common/budget.o otherarch/kcpputils.o otherarch/kcppllmutils.o tools/mtmd/mtmdaudio.o ggml/src/ggml-rpc/ggml-rpc.o ggml/src/ggml-rpc/transport.o kcpp_src/hash.o

MTMD_CORE_OBJS = tools/mtmd/mtmd-model.o tools/mtmd/mtmd-subcontext.o tools/mtmd/mtmd-graph.o vendor/wuffs/wuffs-image.o

# OS specific
ifeq ($(UNAME_S),Linux)
CFLAGS   += -pthread
CXXFLAGS += -pthread
LDFLAGS += -ldl
endif

ifeq ($(OS),Windows_NT)
LDFLAGS += -lws2_32
endif

ifeq ($(UNAME_S),Darwin)
CFLAGS   += -pthread
CXXFLAGS += -pthread
CLANG_VER = $(shell clang -v 2>&1 | head -n 1 | awk 'BEGIN {FS="[. ]"};{print $$1 $$2 $$4}')
ifeq ($(CLANG_VER),Appleclang15)
LDFLAGS += -ld_classic
endif
endif
ifeq ($(UNAME_S),FreeBSD)
CFLAGS   += -pthread
CXXFLAGS += -pthread
endif
ifeq ($(UNAME_S),NetBSD)
CFLAGS   += -pthread
CXXFLAGS += -pthread
endif
ifeq ($(UNAME_S),OpenBSD)
CFLAGS   += -pthread
CXXFLAGS += -pthread
endif
ifeq ($(UNAME_S),$(filter $(UNAME_S),OpenBSD FreeBSD))
ifdef LLAMA_VULKAN
LDFLAGS += -L/usr/local/lib
endif
endif
ifeq ($(UNAME_S),Haiku)
CFLAGS   += -pthread
CXXFLAGS += -pthread
endif

ifdef LLAMA_GPROF
CFLAGS   += -pg
CXXFLAGS += -pg
endif
ifdef LLAMA_PERF
CFLAGS   += -DGGML_PERF
CXXFLAGS += -DGGML_PERF
endif

CCV := $(shell $(CC) --version | head -n 1)
CXXV := $(shell $(CXX) --version | head -n 1)

# Architecture specific
# For x86 based architectures
ifeq ($(UNAME_M),$(filter $(UNAME_M),x86_64 i686 amd64))
ifdef LLAMA_PORTABLE
SIMPLERCFLAGS += -msse3 -mssse3
ifdef LLAMA_NOAVX1
FULLCFLAGS += -msse3 -mssse3
SIMPLECFLAGS += -msse3 -mssse3
else
ifdef LLAMA_NOAVX2
FULLCFLAGS += -mavx -msse3 -mssse3
SIMPLECFLAGS += -mavx -msse3 -mssse3
else
FULLCFLAGS += -mavx2 -msse3 -mssse3 -mfma -mf16c -mavx
SIMPLECFLAGS += -mavx -msse3 -mssse3
endif # LLAMA_NOAVX2
endif # LLAMA_NOAVX1
else
CFLAGS += -march=native -mtune=native
SIMPLECFLAGS += -march=native -mtune=native
SIMPLERCFLAGS += -march=native -mtune=native
FULLCFLAGS += -march=native -mtune=native
endif # LLAMA_PORTABLE
endif # if x86

ifndef LLAMA_NO_ACCELERATE
# Mac M1 - include Accelerate framework.
# `-framework Accelerate` works on Mac Intel as well, with negliable performance boost (as of the predict time).
ifeq ($(UNAME_S),Darwin)
CFLAGS  += -DGGML_USE_ACCELERATE -DGGML_USE_BLAS -DGGML_BLAS_USE_ACCELERATE
CXXFLAGS  += -DGGML_USE_ACCELERATE -DGGML_USE_BLAS -DGGML_BLAS_USE_ACCELERATE
LDFLAGS += -framework Accelerate
OBJS += ggml/src/ggml-blas/ggml-blas.o
endif
endif

# it is recommended to use the CMAKE file to build for cublas if you can - will likely work better
OBJS_CUDA_TEMP_INST = $(patsubst %.cu,%.o,$(wildcard ggml/src/ggml-cuda/template-instances/fattn-tile*.cu))
OBJS_CUDA_TEMP_INST += $(patsubst %.cu,%.o,$(wildcard ggml/src/ggml-cuda/template-instances/fattn-mma*.cu))
OBJS_CUDA_TEMP_INST += $(patsubst %.cu,%.o,$(wildcard ggml/src/ggml-cuda/template-instances/mmq*.cu))
OBJS_CUDA_TEMP_INST += $(patsubst %.cu,%.o,$(wildcard ggml/src/ggml-cuda/template-instances/mmf*.cu))
OBJS_CUDA_TEMP_INST += \
    ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-f16.o \
    ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q4_0-q4_0.o \
	ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q5_1-q5_1.o \
    ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-q8_0.o \
    ggml/src/ggml-cuda/template-instances/fattn-vec-instance-bf16-bf16.o

ifdef LLAMA_CUBLAS
CUBLAS_FLAGS = -DGGML_USE_CUDA -I/usr/local/cuda/include -I/opt/cuda/include -I$(CUDA_PATH)/targets/x86_64-linux/include
CUBLASLD_FLAGS = -lcuda -lcublas -lcudart -lcublasLt -lpthread -ldl -lrt -L/usr/local/cuda/lib64 -L/opt/cuda/lib64 -L$(CUDA_PATH)/targets/x86_64-linux/lib -L$(CUDA_PATH)/lib64/stubs -L/usr/local/cuda/targets/aarch64-linux/lib -L/usr/local/cuda/targets/sbsa-linux/lib -L/usr/lib/wsl/lib
CUBLAS_OBJS = ggml/src/ggml-cuda/ggml-cuda.o otherarch/ggml_v3-cuda.o otherarch/ggml_v2-cuda.o otherarch/ggml_v2-cuda-legacy.o
CUBLAS_OBJS += $(patsubst %.cu,%.o,$(filter-out ggml/src/ggml-cuda/ggml-cuda.cu, $(wildcard ggml/src/ggml-cuda/*.cu)))
CUBLAS_OBJS += $(OBJS_CUDA_TEMP_INST)
NVCC      = nvcc
NVCCFLAGS = --forward-unknown-to-host-compiler -use_fast_math -extended-lambda

# Same rule as CMakeLists.txt: enable CUDA graphs for CUDA 12 and newer.
NVCC_VERSION_MAJOR := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
ifeq ($(shell [ "$(NVCC_VERSION_MAJOR)" -ge 12 ] 2>/dev/null && echo 1),1)
CUBLAS_FLAGS += -DGGML_CUDA_USE_GRAPHS
endif

# Keep old CUDA headers compatible with the C23 math declarations in glibc
# 2.41 and newer without modifying either system package.
ifeq ($(UNAME_S),Linux)
CUDA_GLIBC_COMPAT := kcpp_src/cuda_glibc_compat.h
CUBLAS_CXXFLAGS += -include $(CUDA_GLIBC_COMPAT)
endif

ifdef LLAMA_ADD_CONDA_PATHS
CUBLASLD_FLAGS += -Lconda/envs/linux/lib -Lconda/envs/linux/lib/stubs
endif


# Explicit CUDA targets also work with native CPU builds. In particular, CUDA
# 11.4 cannot use -arch=native (introduced in CUDA 11.5 Update 1).
ifdef LLAMA_ARCHES_CU11
NVCCFLAGS += -Wno-deprecated-gpu-targets \
             -gencode arch=compute_35,code=compute_35 \
             -gencode arch=compute_50,code=compute_50 \
             -gencode arch=compute_61,code=compute_61 \
             -gencode arch=compute_75,code=compute_75 \
             -DKCPP_LIMIT_CUDA_MAX_ARCH=750

else ifdef LLAMA_ARCHES_CU12
NVCCFLAGS += -Wno-deprecated-gpu-targets \
             -gencode arch=compute_50,code=compute_50 \
             -gencode arch=compute_61,code=compute_61 \
             -gencode arch=compute_75,code=compute_75 \
             -gencode arch=compute_80,code=compute_80 \
			 -DKCPP_LIMIT_CUDA_MAX_ARCH=800

else ifdef LLAMA_ARCHES_CU13
NVCCFLAGS += -Wno-deprecated-gpu-targets \
             -gencode arch=compute_75,code=compute_75 \
             -gencode arch=compute_80,code=compute_80 \
             -gencode arch=compute_86,code=compute_86 \
             -gencode arch=compute_89,code=compute_89 \
             -gencode arch=compute_120,code=compute_120 \
			 -DKCPP_LIMIT_CUDA_MAX_ARCH=1200

else ifdef LLAMA_PORTABLE
NVCCFLAGS += -Wno-deprecated-gpu-targets -arch=all

else
NVCCFLAGS += -arch=native
endif

ifdef LLAMA_CUDA_CCBIN
NVCCFLAGS += -ccbin $(LLAMA_CUDA_CCBIN)
endif

ggml/src/ggml-cuda/%.o: ggml/src/ggml-cuda/%.cu ggml/include/ggml.h ggml/src/ggml-common.h ggml/src/ggml-cuda/common.cuh $(CUDA_GLIBC_COMPAT)
	$(NVCC) $(NVCCFLAGS) $(subst -Ofast,-O3,$(CXXFLAGS)) $(CUBLAS_FLAGS) $(HIPFLAGS) $(CUBLAS_CXXFLAGS) -Wno-pedantic -c $< -o $@
ggml/src/ggml-cuda/ggml-cuda.o: ggml/src/ggml-cuda/ggml-cuda.cu ggml/include/ggml-cuda.h ggml/include/ggml.h ggml/include/ggml-backend.h ggml/src/ggml-backend-impl.h ggml/src/ggml-common.h $(wildcard ggml/src/ggml-cuda/*.cuh) $(CUDA_GLIBC_COMPAT)
	$(NVCC) $(NVCCFLAGS) $(subst -Ofast,-O3,$(CXXFLAGS)) $(CUBLAS_FLAGS) $(HIPFLAGS) $(CUBLAS_CXXFLAGS) -Wno-pedantic -c $< -o $@
otherarch/ggml_v2-cuda.o: otherarch/ggml_v2-cuda.cu otherarch/ggml_v2-cuda.h $(CUDA_GLIBC_COMPAT)
	$(NVCC) $(NVCCFLAGS) $(subst -Ofast,-O3,$(CXXFLAGS)) $(CUBLAS_FLAGS) $(HIPFLAGS) $(CUBLAS_CXXFLAGS) -Wno-pedantic -c $< -o $@
otherarch/ggml_v2-cuda-legacy.o: otherarch/ggml_v2-cuda-legacy.cu otherarch/ggml_v2-cuda-legacy.h $(CUDA_GLIBC_COMPAT)
	$(NVCC) $(NVCCFLAGS) $(subst -Ofast,-O3,$(CXXFLAGS)) $(CUBLAS_FLAGS) $(HIPFLAGS) $(CUBLAS_CXXFLAGS) -Wno-pedantic -c $< -o $@
otherarch/ggml_v3-cuda.o: otherarch/ggml_v3-cuda.cu otherarch/ggml_v3-cuda.h $(CUDA_GLIBC_COMPAT)
	$(NVCC) $(NVCCFLAGS) $(subst -Ofast,-O3,$(CXXFLAGS)) $(CUBLAS_FLAGS) $(HIPFLAGS) $(CUBLAS_CXXFLAGS) -Wno-pedantic -c $< -o $@
endif # LLAMA_CUBLAS

ifdef LLAMA_HIPBLAS
ifeq ($(wildcard /opt/rocm),)
ROCM_PATH   ?= /usr
else
ROCM_PATH   ?= /opt/rocm
endif

# Prefer the selected SDK over PATH. Legacy AMD SDKs use llvm/bin, newer
# SDKs use lib/llvm/bin, and distro packages put hipcc/hipconfig in /usr/bin.
ROCM_TOOL_DIRS := $(ROCM_PATH)/bin $(ROCM_PATH)/lib/llvm/bin $(ROCM_PATH)/llvm/bin
HIPCC       ?= $(or $(firstword $(foreach dir,$(ROCM_TOOL_DIRS),$(wildcard $(dir)/hipcc))),$(shell command -v hipcc 2>/dev/null),hipcc)
HIPCC       := $(HIPCC)
HIPCONFIG   ?= $(or $(firstword $(wildcard $(dir $(HIPCC))hipconfig) $(foreach dir,$(ROCM_TOOL_DIRS),$(wildcard $(dir)/hipconfig))),$(shell command -v hipconfig 2>/dev/null))
HIPCONFIG   := $(HIPCONFIG)
HCC         ?= $(HIPCC)
HCXX        ?= $(HIPCC)
# LLAMA_HIPBLAS is specifically the AMD backend, even on CUDA-equipped hosts.
export HIP_PLATFORM := amd
ROCM_CPPFLAGS := $(if $(HIPCONFIG),$(shell HIP_PLATFORM=amd $(HIPCONFIG) --cpp_config))
ROCM_CLANG_DIR := $(if $(HIPCONFIG),$(shell HIP_PLATFORM=amd $(HIPCONFIG) --hipclangpath))
AMDGPU_ARCH ?= $(or $(firstword $(if $(ROCM_CLANG_DIR),$(wildcard $(ROCM_CLANG_DIR)/amdgpu-arch)) $(foreach dir,$(ROCM_TOOL_DIRS),$(wildcard $(dir)/amdgpu-arch))),$(shell command -v amdgpu-arch 2>/dev/null))

# Query once, and skip detection altogether when GPU_TARGETS is supplied.
ifeq ($(origin GPU_TARGETS),undefined)
ROCM_DETECTED_TARGETS := $(if $(AMDGPU_ARCH),$(shell $(AMDGPU_ARCH)))
ifdef LLAMA_PORTABLE
ROCM_RDNA1_TARGETS := gfx1010
ROCM_RDNA2_TARGETS := gfx1030 gfx1031 gfx1032
ROCM_RDNA4_TARGETS := gfx1200 gfx1201
ifeq ($(LLAMA_HIP_GENERIC_TARGETS),1)
ROCM_DETECTED_TARGETS := $(filter-out $(ROCM_RDNA1_TARGETS) $(ROCM_RDNA2_TARGETS) $(ROCM_RDNA4_TARGETS),$(ROCM_DETECTED_TARGETS))
ROCM_RDNA1_TARGETS := gfx10-1-generic
ROCM_RDNA2_TARGETS := gfx10-3-generic
ROCM_RDNA4_TARGETS := gfx12-generic
endif
# RDNA 3 and 3.5 share a generic target but require different MMQ and MMVQ
# launch configurations. Keep their device code specialized, as with CDNA.
# Preserve the original portable coverage, plus gfx1151 for Radeon 8060S.
GPU_TARGETS := $(sort gfx803 gfx900 gfx906 gfx908 gfx90a gfx942 \
                    gfx1100 gfx1101 gfx1102 gfx1151 \
                    $(ROCM_RDNA1_TARGETS) $(ROCM_RDNA2_TARGETS) $(ROCM_RDNA4_TARGETS) $(ROCM_DETECTED_TARGETS))
else
GPU_TARGETS := $(sort $(ROCM_DETECTED_TARGETS))
endif
endif

ROCM_INCLUDE_PATH ?= $(ROCM_PATH)/include
HIPFLAGS   += -DGGML_USE_HIP -DGGML_HIP_NO_VMM -DGGML_USE_CUDA -D__HIP_PLATFORM_AMD__= -I$(ROCM_INCLUDE_PATH) $(ROCM_CPPFLAGS)
# Match the packaging search: an explicit library directory is authoritative.
ifneq ($(strip $(ROCM_LIB_PATH)),)
ROCM_LIB_DIRS := $(ROCM_LIB_PATH)
else
ROCM_LIB_DIRS := $(ROCM_PATH)/lib $(ROCM_PATH)/lib64
ifneq ($(filter /usr /usr/,$(ROCM_PATH)),)
ROCM_MULTIARCH := $(shell dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || $(CXX) -print-multiarch 2>/dev/null)
ROCM_LIB_DIRS += $(addprefix /usr/lib/,$(ROCM_MULTIARCH))
endif
endif
HIPLDFLAGS  += $(foreach dir,$(ROCM_LIB_DIRS),-L$(dir) -Wl,-rpath=$(dir)) -lhipblas -lamdhip64 -lrocblas
HIP_OBJS      += ggml/src/ggml-cuda/ggml-cuda.o otherarch/ggml_v3-cuda.o otherarch/ggml_v2-cuda.o otherarch/ggml_v2-cuda-legacy.o
HIP_OBJS      += $(patsubst %.cu,%.o,$(filter-out ggml/src/ggml-cuda/ggml-cuda.cu, $(wildcard ggml/src/ggml-cuda/*.cu)))
HIP_OBJS      += $(OBJS_CUDA_TEMP_INST)

HIPFLAGS2    += $(addprefix --offload-arch=,$(GPU_TARGETS))
ifneq ($(filter %-generic,$(GPU_TARGETS)),)
HIPFLAGS2    += -mcode-object-version=6
endif
ifeq ($(LLAMA_HIP_OFFLOAD_COMPRESS),1)
HIPFLAGS2    += --offload-compress
endif

# Order-only prerequisites run once per invocation without forcing recompiles.
# Keep these checks out of parse-time conditionals so make clean still works.
.PHONY: rocm-check
rocm-check:
	@test -n "$(strip $(GPU_TARGETS))" || { echo "Error: no AMD GPU targets detected. Set GPU_TARGETS (for example gfx1100), or set AMDGPU_ARCH to the matching LLVM amdgpu-arch tool." >&2; exit 1; }
	@printf '#include <rocblas/rocblas.h>\n#include <hipblas/hipblas.h>\n' | $(CXX) $(CXXFLAGS) $(HIPFLAGS) -x c++ -E - >/dev/null || { echo "Error: ROCm headers are unavailable to $(CXX). Install the matching rocBLAS/hipBLAS development packages, or set ROCM_INCLUDE_PATH to the directory containing rocblas/ and hipblas/." >&2; exit 1; }

$(HIP_OBJS) kcpp_src/kcpp_backend_cublas.o: | rocm-check

ggml/src/ggml-cuda/%.o: ggml/src/ggml-cuda/%.cu ggml/include/ggml.h ggml/src/ggml-common.h ggml/src/ggml-cuda/common.cuh
	$(HCXX) $(CXXFLAGS) $(HIPFLAGS) $(HIPFLAGS2) -x hip -c -o $@ $<
ggml/src/ggml-cuda/ggml-cuda.o: ggml/src/ggml-cuda/ggml-cuda.cu ggml/include/ggml-cuda.h ggml/include/ggml.h ggml/include/ggml-backend.h ggml/src/ggml-backend-impl.h ggml/src/ggml-common.h $(wildcard ggml/src/ggml-cuda/*.cuh)
	$(HCXX) $(CXXFLAGS) $(HIPFLAGS) $(HIPFLAGS2) -x hip -c -o $@ $<
otherarch/ggml_v2-cuda.o: otherarch/ggml_v2-cuda.cu otherarch/ggml_v2-cuda.h
	$(HCXX) $(CXXFLAGS) $(HIPFLAGS) $(HIPFLAGS2) -x hip -c -o $@ $<
otherarch/ggml_v2-cuda-legacy.o: otherarch/ggml_v2-cuda-legacy.cu otherarch/ggml_v2-cuda-legacy.h
	$(HCXX) $(CXXFLAGS) $(HIPFLAGS) $(HIPFLAGS2) -x hip -c -o $@ $<
otherarch/ggml_v3-cuda.o: otherarch/ggml_v3-cuda.cu otherarch/ggml_v3-cuda.h
	$(HCXX) $(CXXFLAGS) $(HIPFLAGS) $(HIPFLAGS2) -x hip -c -o $@ $<
endif # LLAMA_HIPBLAS


ifdef LLAMA_METAL
CFLAGS   += -DGGML_USE_METAL -DGGML_METAL_NDEBUG
CXXFLAGS += -DGGML_USE_METAL
LDFLAGS  += -framework Foundation -framework Metal -framework MetalKit -framework MetalPerformanceShaders
OBJS     += ggml/src/ggml-metal/ggml-metal.o ggml/src/ggml-metal/ggml-metal-device.o ggml/src/ggml-metal/ggml-metal-device-m.o ggml/src/ggml-metal/ggml-metal-context-m.o ggml/src/ggml-metal/ggml-metal-common.o ggml/src/ggml-metal/ggml-metal-ops.o ggml/src/ggml-metal/ggml-metal-tuning.o ggml/src/ggml-metal/ggml-metal-fusion.o

ggml/src/ggml-metal/ggml-metal-common.o: ggml/src/ggml-metal/ggml-metal-common.cpp ggml/src/ggml-metal/ggml-metal-common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-ops.o: ggml/src/ggml-metal/ggml-metal-ops.cpp ggml/src/ggml-metal/ggml-metal-ops.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-tuning.o: ggml/src/ggml-metal/ggml-metal-tuning.cpp ggml/src/ggml-metal/ggml-metal-tuning.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-fusion.o: ggml/src/ggml-metal/ggml-metal-fusion.cpp ggml/src/ggml-metal/ggml-metal-fusion.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal.o: ggml/src/ggml-metal/ggml-metal.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-device.o: ggml/src/ggml-metal/ggml-metal-device.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-device-m.o: ggml/src/ggml-metal/ggml-metal-device.m ggml/src/ggml-metal/ggml-metal-impl.h ggml/include/ggml-metal.h ggml/src/ggml-common.h
	@echo "== Preparing Metal kernel resources =="
	@mkdir -p kernels
	@cp ggml/src/ggml-metal/kernels/*.metal ggml/src/ggml-metal/kernels/*.h kernels/
	@cp ggml/src/ggml-common.h ggml/src/ggml-metal/ggml-metal-impl.h kernels/
	$(CC) $(CFLAGS) -c $< -o $@

ggml/src/ggml-metal/ggml-metal-context-m.o: ggml/src/ggml-metal/ggml-metal-context.m ggml/src/ggml-metal/ggml-metal-impl.h ggml/include/ggml-metal.h
	$(CC) $(CFLAGS) -c $< -o $@
endif # LLAMA_METAL

ifneq ($(filter aarch64%,$(UNAME_M)),)
# Apple M1, M2, etc.
# Raspberry Pi 3, 4, Zero 2 (64-bit)
ifdef LLAMA_PORTABLE
CFLAGS +=
CXXFLAGS +=
else
# sve is cooked on termux so we are disabling it
ifeq ($(UNAME_O), Android)
ifneq ($(findstring clang, $(CCV)), )
CFLAGS += -mcpu=native+nosve
CXXFLAGS += -mcpu=native+nosve
else
CFLAGS += -mcpu=native
CXXFLAGS += -mcpu=native
endif
else
CFLAGS += -mcpu=native
CXXFLAGS += -mcpu=native
endif
endif
endif

ifneq ($(filter armv6%,$(UNAME_M)),)
# Raspberry Pi 1, Zero
CFLAGS 	 += -mfpu=neon-fp-armv8 -mfp16-format=ieee -mno-unaligned-access
CXXFLAGS += -mfpu=neon-fp-armv8 -mfp16-format=ieee -mno-unaligned-access
endif
ifneq ($(filter armv7%,$(UNAME_M)),)
# Raspberry Pi 2
CFLAGS   += -mfpu=neon-fp-armv8 -mfp16-format=ieee -mno-unaligned-access -funsafe-math-optimizations
CXXFLAGS += -mfpu=neon-fp-armv8 -mfp16-format=ieee -mno-unaligned-access -funsafe-math-optimizations
endif
ifneq ($(filter armv8%,$(UNAME_M)),)
# Raspberry Pi 3, 4, Zero 2 (32-bit)
CFLAGS   += -mno-unaligned-access
CXXFLAGS += -mno-unaligned-access
ifneq ($(findstring clang, $(CCV)), ) #cl doesnt support this and sometimes androids end up here
CFLAGS 	 += -mfp16-format=ieee
CXXFLAGS += -mfp16-format=ieee
endif
endif

ifneq ($(filter ppc64%,$(UNAME_M)),)
POWER9_M := $(shell grep "POWER9" /proc/cpuinfo)
ifneq (,$(findstring POWER9,$(POWER9_M)))
CFLAGS   += -mcpu=power9
CXXFLAGS += -mcpu=power9
endif
endif


DEFAULT_BUILD =
FAILSAFE_BUILD =
NOAVX2_BUILD =
CUBLAS_BUILD =
HIPBLAS_BUILD =
VULKAN_BUILD =
VULKAN_LIB =
NOTIFY_MSG =

ifeq ($(OS),Windows_NT)
DEFAULT_BUILD = $(CXX) $(CXXFLAGS)  $^ -shared -o $@.dll $(LDFLAGS)
ifdef LLAMA_PORTABLE
FAILSAFE_BUILD = $(CXX) $(CXXFLAGS) $^ -shared -o $@.dll $(LDFLAGS)
NOAVX2_BUILD = $(CXX) $(CXXFLAGS) $^ -shared -o $@.dll $(LDFLAGS)
endif

ifdef LLAMA_VULKAN
VULKAN_LIB = kcpp_src/lib/vulkan-1.lib
VULKAN_BUILD = $(CXX) $(CXXFLAGS) $^ $(VULKAN_LIB) -shared -o $@.dll $(LDFLAGS)
endif

ifdef LLAMA_CUBLAS
CUBLAS_BUILD = $(CXX) $(CXXFLAGS) $(CUBLAS_FLAGS) $^ -shared -o $@.dll $(CUBLASLD_FLAGS) $(LDFLAGS)
endif
ifdef LLAMA_HIPBLAS
HIPBLAS_BUILD = $(HCXX) $(CXXFLAGS) $(HIPFLAGS) $^ -shared -o $@.dll $(HIPLDFLAGS) $(LDFLAGS)
endif
else
DEFAULT_BUILD = $(CXX) $(CXXFLAGS)  $^ -shared -o $@.so $(LDFLAGS)
ifdef LLAMA_PORTABLE
ifeq ($(UNAME_M),$(filter $(UNAME_M),x86_64 i686 amd64))
FAILSAFE_BUILD = $(CXX) $(CXXFLAGS)  $^ -shared -o $@.so $(LDFLAGS)
NOAVX2_BUILD = $(CXX) $(CXXFLAGS)  $^ -shared -o $@.so $(LDFLAGS)
endif
endif

ifdef LLAMA_CUBLAS
CUBLAS_BUILD = $(CXX) $(CXXFLAGS) $(CUBLAS_FLAGS) $^ -shared -o $@.so $(CUBLASLD_FLAGS) $(LDFLAGS)
endif
ifdef LLAMA_HIPBLAS
HIPBLAS_BUILD = $(HCXX) $(CXXFLAGS) $(HIPFLAGS) $^ -shared -o $@.so $(HIPLDFLAGS) $(LDFLAGS)
endif
ifdef LLAMA_VULKAN
VULKAN_LIB = -lvulkan
VULKAN_BUILD = $(CXX) $(CXXFLAGS) $^ $(VULKAN_LIB) -shared -o $@.so $(LDFLAGS)
endif
endif

ifndef LLAMA_CUBLAS
ifndef LLAMA_HIPBLAS
ifndef LLAMA_VULKAN
ifndef LLAMA_METAL
NOTIFY_MSG = @echo -e '\n***\nYou did a basic CPU build. For faster speeds, consider installing and linking a GPU library. For example, set LLAMA_VULKAN=1 to compile with Vulkan support. Add LLAMA_PORTABLE=1 to make a sharable build that other devices can use. Read the KoboldCpp Wiki for more information. This is just a reminder, not an error.\n***\n'
endif
endif
endif
endif

KCPP_VK_OBJECT = $(if $(NO_VULKAN_EXTENSIONS),ggml/src/ggml-vulkan/ggml-vulkan-noext.o,ggml/src/ggml-vulkan/ggml-vulkan.o)
VKGEN_DIR = ggml/src/ggml-vulkan/vulkan-shaders
VKGEN_HPP = ggml/src/ggml-vulkan-shaders.hpp
VKGEN_CPP = ggml/src/ggml-vulkan-shaders.cpp
VKGEN_GLSLC = kcpp_src/bin/$(if $(filter Windows_NT,$(OS)),glslc.exe,glslc-linux)
KCPP_VULKAN_BF16_OUTPUT ?= 0
KCPP_VULKAN_ADRENO ?= $(if $(filter arm% aarch64% ARM%,$(UNAME_M))$(filter Android,$(UNAME_O)),1,0)
VKGEN_FLAGS = -DKCPP_VULKAN_BF16_OUTPUT=$(KCPP_VULKAN_BF16_OUTPUT) -DKCPP_VULKAN_ADRENO=$(KCPP_VULKAN_ADRENO)


#
# Print build information
#

$(info I koboldcpp build info: )
$(info I UNAME_S:  $(UNAME_S))
$(info I UNAME_P:  $(UNAME_P))
$(info I UNAME_M:  $(UNAME_M))
$(info I UNAME_O:  $(UNAME_O))
$(info I CFLAGS:   $(CFLAGS))
$(info I CXXFLAGS: $(CXXFLAGS))
$(info I LDFLAGS:  $(LDFLAGS))
$(info I CC:       $(CCV))
$(info I CXX:      $(CXXV))
$(info )

#
# Build library
#

ggml/src/ggml.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml_v4_failsafe.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(NONECFLAGS) -c $< -o $@
ggml/src/ggml_v4_noavx2.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml_v4_cublas.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(FULLCFLAGS) $(CUBLAS_FLAGS) $(HIPFLAGS) -c $< -o $@
ggml/src/ggml_v4_vulkan.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(FULLCFLAGS) $(VULKAN_FLAGS) -c $< -o $@
ggml/src/ggml_v4_vulkan_noavx2.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(SIMPLECFLAGS) $(VULKAN_FLAGS) -c $< -o $@
ggml/src/ggml_v4_vulkan_failsafe.o: ggml/src/ggml.c ggml/include/ggml.h
	$(CC)  $(CFLAGS) $(NONECFLAGS) $(VULKAN_FLAGS) -c $< -o $@

# addon cpu files
ggml/src/ggml-cpu/ggml-cpu.o: ggml/src/ggml-cpu/ggml-cpu.c ggml/include/ggml-cpu.h
	$(CC)  $(CFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-cpu_v4_failsafe.o: ggml/src/ggml-cpu/ggml-cpu.c ggml/include/ggml-cpu.h
	$(CC)  $(CFLAGS) $(NONECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-cpu_v4_noavx2.o: ggml/src/ggml-cpu/ggml-cpu.c ggml/include/ggml-cpu.h
	$(CC)  $(CFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-binops.o: ggml/src/ggml-cpu/binary-ops.cpp ggml/src/ggml-cpu/binary-ops.h ggml/src/ggml-cpu/common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-unops.o: ggml/src/ggml-cpu/unary-ops.cpp ggml/src/ggml-cpu/unary-ops.h ggml/src/ggml-cpu/common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-ops.o: ggml/src/ggml-cpu/ops.cpp ggml/src/ggml-cpu/ops.h
	$(CXX) $(CXXFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-ops-noavx2.o: ggml/src/ggml-cpu/ops.cpp ggml/src/ggml-cpu/ops.h
	$(CXX) $(CXXFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-ops-failsafe.o: ggml/src/ggml-cpu/ops.cpp ggml/src/ggml-cpu/ops.h
	$(CXX) $(CXXFLAGS) $(NONECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-vec.o: ggml/src/ggml-cpu/vec.cpp ggml/src/ggml-cpu/vec.h
	$(CXX) $(CXXFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-vec-noavx2.o: ggml/src/ggml-cpu/vec.cpp ggml/src/ggml-cpu/vec.h
	$(CXX) $(CXXFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-vec-failsafe.o: ggml/src/ggml-cpu/vec.cpp ggml/src/ggml-cpu/vec.h
	$(CXX) $(CXXFLAGS) $(NONECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/tiled/ggml-tiled.o: ggml/src/ggml-cpu/tiled/tiled.cpp ggml/src/ggml-cpu/tiled/tiled.h ggml/src/ggml-cpu/tiled/tiled-kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o: ggml/src/ggml-cpu/tiled/tiled-kernel.cpp ggml/src/ggml-cpu/tiled/tiled-kernel.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

#quants
ggml/src/ggml-quants.o: ggml/src/ggml-quants.c ggml/include/ggml.h ggml/src/ggml-quants.h ggml/src/ggml-common.h
	$(CC)  $(CFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-quants_noavx2.o: ggml/src/ggml-quants.c ggml/include/ggml.h ggml/src/ggml-quants.h ggml/src/ggml-common.h
	$(CC)  $(CFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-quants_noavx1.o: ggml/src/ggml-quants.c ggml/include/ggml.h ggml/src/ggml-quants.h ggml/src/ggml-common.h
	$(CC)  $(CFLAGS) $(SIMPLERCFLAGS) -c $< -o $@
ggml/src/ggml-quants_failsafe.o: ggml/src/ggml-quants.c ggml/include/ggml.h ggml/src/ggml-quants.h ggml/src/ggml-common.h
	$(CC)  $(CFLAGS) $(NONECFLAGS) -c $< -o $@

#cpu quants
ggml/src/ggml-cpu/ggml-cpu-quants.o: ggml/src/ggml-cpu/quants.c ggml/include/ggml.h ggml/src/ggml-cpu/quants.h ggml/src/ggml-common.h
	$(CC)  $(CFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-quantmapper.o: ggml/src/ggml-cpu/kcpp-quantmapper.c
	$(CC)  $(CFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-quantmapper_noavx2.o: ggml/src/ggml-cpu/kcpp-quantmapper.c
	$(CC)  $(CFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-quantmapper_noavx1.o: ggml/src/ggml-cpu/kcpp-quantmapper.c
	$(CC)  $(CFLAGS) $(SIMPLERCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-quantmapper_failsafe.o: ggml/src/ggml-cpu/kcpp-quantmapper.c
	$(CC)  $(CFLAGS) $(NONECFLAGS) -c $< -o $@

#aarch64 repack
ggml/src/ggml-cpu/ggml-repack.o: ggml/src/ggml-cpu/repack.cpp ggml/include/ggml.h ggml/src/ggml-cpu/repack.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-repackmapper.o: ggml/src/ggml-cpu/kcpp-repackmapper.cpp
	$(CXX) $(CXXFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-repackmapper_noavx2.o: ggml/src/ggml-cpu/kcpp-repackmapper.cpp
	$(CXX) $(CXXFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-repackmapper_noavx1.o: ggml/src/ggml-cpu/kcpp-repackmapper.cpp
	$(CXX) $(CXXFLAGS) $(SIMPLERCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/kcpp-repackmapper_failsafe.o: ggml/src/ggml-cpu/kcpp-repackmapper.cpp
	$(CXX) $(CXXFLAGS) $(NONECFLAGS) -c $< -o $@

#sgemm
ggml/src/ggml-cpu/llamafile/sgemm.o: ggml/src/ggml-cpu/llamafile/sgemm.cpp ggml/src/ggml-cpu/llamafile/sgemm.h ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) $(FULLCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/llamafile/sgemm_noavx2.o: ggml/src/ggml-cpu/llamafile/sgemm.cpp ggml/src/ggml-cpu/llamafile/sgemm.h ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) $(SIMPLECFLAGS) -c $< -o $@
ggml/src/ggml-cpu/llamafile/sgemm_noavx1.o: ggml/src/ggml-cpu/llamafile/sgemm.cpp ggml/src/ggml-cpu/llamafile/sgemm.h ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) $(SIMPLERCFLAGS) -c $< -o $@
ggml/src/ggml-cpu/llamafile/sgemm_failsafe.o: ggml/src/ggml-cpu/llamafile/sgemm.cpp ggml/src/ggml-cpu/llamafile/sgemm.h ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) $(NONECFLAGS) -c $< -o $@

#there's no intrinsics or special gpu ops used here, so we can have a universal object
ggml/src/ggml-alloc.o: ggml/src/ggml-alloc.c ggml/include/ggml.h ggml/include/ggml-alloc.h
	$(CC)  $(CFLAGS) -c $< -o $@
tools/mtmd/mtmd.o: tools/mtmd/mtmd.cpp tools/mtmd/mtmd.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
vendor/wuffs/wuffs-image.o: vendor/wuffs/wuffs-image.c vendor/wuffs/wuffs-image.h
	$(CC) $(CFLAGS) -c $< -o $@
tools/mtmd/mtmd-helper.o: tools/mtmd/mtmd-helper.cpp tools/mtmd/mtmd-helper.h vendor/wuffs/wuffs-image.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
tools/mtmd/mtmd-helper-gen.o: tools/mtmd/mtmd-helper-gen.cpp tools/mtmd/mtmd-helper-common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
tools/mtmd/mtmd-image.o: tools/mtmd/mtmd-image.cpp tools/mtmd/mtmd-image.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
kcpp_src/hash.o: kcpp_src/hash.cpp vendor/hash/hash.cpp vendor/hash/hash.h vendor/hash/sha256/sha256.c vendor/hash/sha256/sha256.h vendor/hash/rotate-bits/rotate-bits.h
	$(CXX) $(CXXFLAGS) -I./vendor/hash -c $< -o $@
common/unicode-common.o: common/unicode.cpp common/unicode.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
src/unicode.o: src/unicode.cpp src/unicode.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
src/unicode-data.o: src/unicode-data.cpp src/unicode-data.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-cpu-traits.o: ggml/src/ggml-cpu/traits.cpp ggml/src/ggml-cpu/traits.h ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-threading.o: ggml/src/ggml-threading.cpp ggml/include/ggml.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-cpu/ggml-cpu-cpp.o: ggml/src/ggml-cpu/ggml-cpu.cpp ggml/include/ggml.h ggml/src/ggml-common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/gguf.o: ggml/src/gguf.cpp ggml/include/gguf.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
otherarch/kcpputils.o: otherarch/utils.cpp otherarch/utils.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
otherarch/kcppllmutils.o: otherarch/llmutils.cpp otherarch/llmutils.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
tools/mtmd/mtmdaudio.o: tools/mtmd/mtmd-audio.cpp tools/mtmd/mtmd-audio.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-backend.o: ggml/src/ggml-backend.cpp ggml/src/ggml-backend-impl.h ggml/include/ggml.h ggml/include/ggml-backend.h
	$(CXX)  $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-backend-meta.o: ggml/src/ggml-backend-meta.cpp ggml/src/ggml-backend-impl.h ggml/include/ggml.h ggml/include/ggml-backend.h
	$(CXX)  $(CXXFLAGS) -c $< -o $@

#these have special gpu defines
ggml/src/ggml-backend-reg_default.o: ggml/src/ggml-backend-reg.cpp ggml/src/ggml-backend-impl.h ggml/include/ggml.h ggml/include/ggml-backend.h ggml/include/ggml-cpu.h
	$(CXX)  $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-backend-reg_vulkan.o: ggml/src/ggml-backend-reg.cpp ggml/src/ggml-backend-impl.h ggml/include/ggml.h ggml/include/ggml-backend.h ggml/include/ggml-cpu.h
	$(CXX)  $(CXXFLAGS) $(VULKAN_FLAGS) -c $< -o $@
ggml/src/ggml-backend-reg_cublas.o: ggml/src/ggml-backend-reg.cpp ggml/src/ggml-backend-impl.h ggml/include/ggml.h ggml/include/ggml-backend.h ggml/include/ggml-cpu.h
	$(CXX)  $(CXXFLAGS) $(CUBLAS_FLAGS) $(HIPFLAGS) -c $< -o $@
tools/mtmd/mtmd-model.o: tools/mtmd/mtmd-model.cpp tools/mtmd/mtmd-model.h tools/mtmd/mtmd-impl.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
tools/mtmd/mtmd-subcontext.o: tools/mtmd/mtmd-subcontext.cpp tools/mtmd/mtmd-subcontext.h tools/mtmd/mtmd-graph.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
tools/mtmd/mtmd-graph.o: tools/mtmd/mtmd-graph.cpp tools/mtmd/mtmd-graph.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

#rpc
ggml/src/ggml-rpc/ggml-rpc.o: ggml/src/ggml-rpc/ggml-rpc.cpp ggml/include/ggml-rpc.h ggml/src/ggml-rpc/transport.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
ggml/src/ggml-rpc/transport.o: ggml/src/ggml-rpc/transport.cpp ggml/src/ggml-rpc/transport.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

#this is only used for accelerate
ggml/src/ggml-blas/ggml-blas.o: ggml/src/ggml-blas/ggml-blas.cpp ggml/include/ggml-blas.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

#version 3 libs
otherarch/ggml_v3.o: otherarch/ggml_v3.c otherarch/ggml_v3.h
	$(CC)  $(FASTCFLAGS) $(FULLCFLAGS) -c $< -o $@
otherarch/ggml_v3_failsafe.o: otherarch/ggml_v3.c otherarch/ggml_v3.h
	$(CC)  $(FASTCFLAGS) $(NONECFLAGS) -c $< -o $@
otherarch/ggml_v3_noavx2.o: otherarch/ggml_v3.c otherarch/ggml_v3.h
	$(CC)  $(FASTCFLAGS) $(SIMPLECFLAGS) -c $< -o $@
otherarch/ggml_v3_cublas.o: otherarch/ggml_v3.c otherarch/ggml_v3.h
	$(CC)  $(FASTCFLAGS) $(FULLCFLAGS) $(CUBLAS_FLAGS) $(HIPFLAGS) -c $< -o $@

#version 2 libs
otherarch/ggml_v2.o: otherarch/ggml_v2.c otherarch/ggml_v2.h
	$(CC)  $(FASTCFLAGS) $(FULLCFLAGS) -c $< -o $@
otherarch/ggml_v2_failsafe.o: otherarch/ggml_v2.c otherarch/ggml_v2.h
	$(CC)  $(FASTCFLAGS) $(NONECFLAGS) -c $< -o $@
otherarch/ggml_v2_noavx2.o: otherarch/ggml_v2.c otherarch/ggml_v2.h
	$(CC)  $(FASTCFLAGS) $(SIMPLECFLAGS) -c $< -o $@
otherarch/ggml_v2_cublas.o: otherarch/ggml_v2.c otherarch/ggml_v2.h
	$(CC)  $(FASTCFLAGS) $(FULLCFLAGS) $(CUBLAS_FLAGS) $(HIPFLAGS) -c $< -o $@

#extreme old version compat
otherarch/ggml_v1.o: otherarch/ggml_v1.c otherarch/ggml_v1.h
	$(CC)  $(FASTCFLAGS) $(FULLCFLAGS) -c $< -o $@
otherarch/ggml_v1_failsafe.o: otherarch/ggml_v1.c otherarch/ggml_v1.h
	$(CC)  $(FASTCFLAGS) $(NONECFLAGS) -c $< -o $@

#vulkan
# ggml-vulkan.cpp textually includes these implementation files, so make must
# rebuild the object whenever any of them changes.
GGML_VULKAN_INCLUDED_SRCS = kcpp_src/vulkan_codegen_disabled.h ggml/src/ggml-vulkan/ggml-vulkan-codegen.h ggml/src/ggml-vulkan/ggml-vulkan-types.h ggml/src/ggml-vulkan/ggml-vulkan-common.h ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp ggml/src/ggml-vulkan/ggml-vulkan-debug.cpp ggml/src/ggml-vulkan/ggml-vulkan-comm.cpp

# All CPU variants share the same precompiled shaders. The compatibility
# backend restricts device features before enabling extensions.
ggml/src/ggml-vulkan/ggml-vulkan.o ggml/src/ggml-vulkan/ggml-vulkan-noext.o: ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml/include/ggml-vulkan.h $(GGML_VULKAN_INCLUDED_SRCS) $(VKGEN_CPP) $(VKGEN_HPP) Makefile
	$(CXX) $(CXXFLAGS) $(if $(filter ggml/src/ggml-vulkan/ggml-vulkan-noext.o,$@),-DNO_VULKAN_EXTENSIONS) $(VULKAN_FLAGS) -c $< -o $@
ggml/src/ggml-vulkan-shaders.o: $(VKGEN_CPP) $(VKGEN_HPP)
	$(CXX) $(CXXFLAGS) $(VULKAN_FLAGS) -c $< -o $@

# intermediate objects
src/llama.o: src/llama.cpp ggml/include/ggml.h ggml/include/ggml-alloc.h ggml/include/ggml-backend.h ggml/include/ggml-cuda.h ggml/include/ggml-metal.h include/llama.h otherarch/llama-util.h src/llama-chat.cpp src/llama-mmap.cpp src/llama-context.cpp src/llama-adapter.cpp src/llama-arch.cpp src/llama-batch.cpp src/llama-vocab.cpp src/llama-vocab-regex.cpp src/llama-vocab-regex.h src/llama-grammar.cpp src/llama-sampler.cpp src/llama-kv-cache.cpp src/llama-kv-cache-dsa.cpp src/llama-kv-cache-dsv4.cpp src/llama-kv-cache-iswa.cpp src/llama-kv-cache-msa.cpp src/llama-memory-hybrid.cpp src/llama-memory-hybrid-iswa.cpp src/llama-memory-recurrent.cpp src/llama-model-loader.cpp src/llama-model-saver.cpp src/llama-quant.cpp src/llama-hparams.cpp src/llama-graph.cpp src/llama-io.cpp src/llama-memory.cpp src/llama-moe-cache.cpp common/fit.cpp ggml/include/ggml.h ggml/include/ggml-cpu.h ggml/include/ggml-cuda.h include/llama.h otherarch/llama-util.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
src/llama-model.o: src/llama-model.cpp src/llama-model.h src/models/models.h ggml/include/ggml.h include/llama.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
src/llama.o: common/fit.h

common/common.o: common/common.cpp common/common.h common/log.h common/fit.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/common-json.o: common/json.cpp common/json.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/speculative.o: common/speculative.cpp common/speculative.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/sampling.o: common/sampling.cpp common/common.h common/sampling.h common/log.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/console.o: common/console.cpp common/console.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
kcpp_src/expose.o: kcpp_src/expose.cpp kcpp_src/expose.h kcpp_src/model_adapter.cpp kcpp_src/model_file_probe.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
src/llama-impl.o: src/llama-impl.cpp src/llama-impl.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/budget.o: common/reasoning-budget.cpp common/reasoning-budget.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/chat.o: common/chat.cpp common/chat.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
common/chat-tts-norm.o: common/chat-tts-norm.cpp common/chat-tts-norm.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

# sdcpp thirdparty is listed explicitly: some of its .c files (utf8proc_data.c
# and the oniguruma unicode_*_data.c) are #included by other sources and must
# not be compiled directly.
SDCPP_THIRDPARTY_BASENAMES := thirdparty/darts.h thirdparty/miniz.h thirdparty/oniguruma/ascii.c thirdparty/oniguruma/oniguruma.h thirdparty/oniguruma/regcomp.c thirdparty/oniguruma/regenc.c thirdparty/oniguruma/regenc.h thirdparty/oniguruma/regerror.c thirdparty/oniguruma/regexec.c thirdparty/oniguruma/regint.h thirdparty/oniguruma/regparse.c thirdparty/oniguruma/regparse.h thirdparty/oniguruma/st.c thirdparty/oniguruma/st.h thirdparty/oniguruma/unicode.c thirdparty/oniguruma/unicode_fold1_key.c thirdparty/oniguruma/unicode_fold2_key.c thirdparty/oniguruma/unicode_fold3_key.c thirdparty/oniguruma/unicode_unfold_key.c thirdparty/oniguruma/utf8.c thirdparty/stb_image_resize.h thirdparty/stb_image_write.h thirdparty/utf8proc/utf8proc.c thirdparty/utf8proc/utf8proc.h thirdparty/zip.c thirdparty/zip.h

# sdcpp sources/headers are discovered at build time, so new files under
# include/, src/ and examples/ are picked up without editing this Makefile.
SDCPP_SRC_BASENAMES := $(sort $(shell cd otherarch/sdcpp && find include src -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \)))
# download_file.cpp/download_http.cpp need OpenSSL and cpp-httplib, which this
# build does not provide (download.cpp only uses them under CPPHTTPLIB_OPENSSL_SUPPORT).
SDCPP_EXAMPLES_BASENAMES := $(filter-out examples/common/download_file.cpp examples/common/download_http.cpp,$(sort $(shell cd otherarch/sdcpp && find examples/common examples/cli -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \))))
SDCPP_VOCAB_BASENAMES := $(filter-out src/tokenizers/vocab/vocab.h,$(sort $(shell cd otherarch/sdcpp && find src/tokenizers/vocab -type f \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \))))

# The vocab tables (.hpp) and vocab.cpp, together with convert.cpp and
# version.cpp, are only linked with sdmain
SDCPP_COMMON_BASENAMES := $(filter-out src/tokenizers/vocab/%.hpp src/tokenizers/vocab/vocab.cpp src/convert.cpp src/version.cpp,$(SDCPP_SRC_BASENAMES)) $(SDCPP_THIRDPARTY_BASENAMES)
SDCPP_MAIN_BASENAMES := $(SDCPP_EXAMPLES_BASENAMES) $(SDCPP_VOCAB_BASENAMES) src/convert.cpp src/version.cpp

include vendor/tinylibwebp/sources.mk

$(OBJS_TINYLIBWEBP): $(TINYLIBWEBP_HEADERS)

vendor/tinylibwebp/%.o: vendor/tinylibwebp/%.c
	$(CC) $(TINYLIBWEBP_CFLAGS) -c $< -o $@

$(LIB_TINYLIBWEBP): $(OBJS_TINYLIBWEBP)
	$(AR) rcs $@ $^

tinylibwebp: $(LIB_TINYLIBWEBP)

tinylibwebp-smoke: $(LIB_TINYLIBWEBP) vendor/tinylibwebp/tests/anim_smoke.c
	$(CC) $(TINYLIBWEBP_CFLAGS) vendor/tinylibwebp/tests/anim_smoke.c $(LIB_TINYLIBWEBP) -o vendor/tinylibwebp/tests/anim_smoke.exe -lm
	vendor/tinylibwebp/tests/anim_smoke.exe


SOURCES_SDCOMMON := $(foreach f,$(SDCPP_COMMON_BASENAMES),otherarch/sdcpp/$(f))
HEADERS_SDCOMMON := $(filter %.h,$(SOURCES_SDCOMMON)) $(filter %.hpp, $(SOURCES_SDCOMMON))
OBJS_SDCOMMON := $(patsubst %.cpp,%.o,$(filter %.cpp,$(SOURCES_SDCOMMON))) $(patsubst %.c,%.o,$(filter %.c,$(SOURCES_SDCOMMON)))
SDCPP_COMMON_CPP_OBJS := $(patsubst %.cpp,%.o,$(filter %.cpp,$(SOURCES_SDCOMMON)))

SOURCES_SDMAIN := $(foreach f,$(SDCPP_MAIN_BASENAMES),otherarch/sdcpp/$(f))
HEADERS_SDMAIN := $(filter %.h,$(SOURCES_SDMAIN)) $(filter %.hpp, $(SOURCES_SDMAIN))
OBJS_SDMAIN := $(patsubst %.cpp,%.o,$(filter %.cpp,$(SOURCES_SDMAIN)))

# Compiler-generated exact per-object dependencies. Objects without a .d file
# fall back to the coarse all-headers rules until their next compilation.
SDCPP_DEPS := $(OBJS_SDCOMMON:.o=.d) $(OBJS_SDMAIN:.o=.d) otherarch/sdcpp/sdtype_adapter.d otherarch/sdcpp/kcpp_media.d
-include $(SDCPP_DEPS)

# coarse fallback: only objects without a .d file depend on all sdcpp headers
# (.c objects never had header dependencies)
$(patsubst %.d,%.o,$(filter-out $(wildcard $(SDCPP_COMMON_CPP_OBJS:.o=.d)),$(SDCPP_COMMON_CPP_OBJS:.o=.d))): $(HEADERS_SDCOMMON)
$(patsubst %.d,%.o,$(filter-out $(wildcard $(OBJS_SDMAIN:.o=.d)),$(OBJS_SDMAIN:.o=.d))): $(HEADERS_SDMAIN)

# api_templates.h is generated from the .dgl templates (upstream generates it
# with CMake, which the KoboldCpp build does not use). In steady state the .d
# files track it; generation_template.o needs it explicitly so the header
# exists on a clean build (no .d files yet).
SDCPP_API_TEMPLATES := $(sort $(wildcard otherarch/sdcpp/src/api/templates/*.dgl))
otherarch/sdcpp/src/api/api_templates.h: $(SDCPP_API_TEMPLATES) otherarch/sdcpp/api_templates_gen.sh
	sh otherarch/sdcpp/api_templates_gen.sh $@ $(SDCPP_API_TEMPLATES)

otherarch/sdcpp/src/api/generation_template.o: otherarch/sdcpp/src/api/api_templates.h

otherarch/sdcpp/src/%.o: otherarch/sdcpp/src/%.cpp
	$(CXX) -DUTF8PROC_STATIC -DSD_USE_UPSTREAM_GGML -I./otherarch/sdcpp/include -I./otherarch/sdcpp/src -I./otherarch/sdcpp/src/core -I./vendor/nlohmann -I./otherarch/sdcpp/thirdparty/oniguruma -I./otherarch/sdcpp/thirdparty/utf8proc $(CXXFLAGS) -MMD -MP -c $< -o $@

otherarch/sdcpp/thirdparty/oniguruma/%.o: otherarch/sdcpp/thirdparty/oniguruma/%.c
	$(CC) $(CFLAGS) -I./otherarch/sdcpp/thirdparty/oniguruma -MMD -MP -c $< -o $@

otherarch/sdcpp/thirdparty/utf8proc/%.o: otherarch/sdcpp/thirdparty/utf8proc/%.c
	$(CC) -DUTF8PROC_STATIC $(CFLAGS) -I./otherarch/sdcpp/thirdparty/utf8proc -MMD -MP -c $< -o $@

otherarch/sdcpp/examples/%.o: otherarch/sdcpp/examples/%.cpp
	$(CXX) -I./otherarch/sdcpp/include -I./otherarch/sdcpp/examples -I./vendor/nlohmann $(CXXFLAGS) -MMD -MP -c $< -o $@

# header fallback for sdtype_adapter.o when no .d file exists
SDCPP_ADAPTER_HEADERS := otherarch/sdcpp/include/stable-diffusion.h otherarch/sdcpp/src/kcpp_sd_extensions.h otherarch/sdcpp/src/conditioning/prompt_input.h kcpp_src/model_adapter.h kcpp_src/model_file_probe.h otherarch/sdcpp/kcpp_media.h otherarch/utils.h
otherarch/sdcpp/sdtype_adapter.o: otherarch/sdcpp/sdtype_adapter.cpp $(if $(wildcard otherarch/sdcpp/sdtype_adapter.d),,$(SDCPP_ADAPTER_HEADERS))
	$(CXX) -I./otherarch/sdcpp/include -I./otherarch/sdcpp/src -I./vendor/nlohmann -I./vendor/tinylibwebp/src $(CXXFLAGS) -MMD -MP -c $< -o $@

# header fallback for kcpp_media.o when no .d file exists
SDCPP_MEDIA_HEADERS := otherarch/sdcpp/kcpp_media.h otherarch/sdcpp/include/stable-diffusion.h otherarch/sdcpp/avi_writer.h otherarch/sdcpp/msf_gif.h otherarch/sdcpp/thirdparty/stb_image_write.h otherarch/sdcpp/thirdparty/stb_image_resize.h otherarch/utils.h otherarch/webp_image.h vendor/tinylibwebp/src/webp/decode.h vendor/tinylibwebp/src/webp/encode.h vendor/tinylibwebp/src/webp/mux.h
otherarch/sdcpp/kcpp_media.o: otherarch/sdcpp/kcpp_media.cpp $(if $(wildcard otherarch/sdcpp/kcpp_media.d),,$(SDCPP_MEDIA_HEADERS))
	$(CXX) -I./otherarch/sdcpp/include -I./otherarch/sdcpp/src -I./vendor/tinylibwebp/src $(CXXFLAGS) -MMD -MP -c $< -o $@

kcpp_src/kcpp_sdcpp_tokenizer.o: kcpp_src/sdcpp_gguf_tokenizer.cpp kcpp_src/sdcpp_gguf_tokenizer.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

kcpp_src/model_file_probe.o: kcpp_src/model_file_probe.cpp kcpp_src/model_file_probe.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

otherarch/sdcpp/thirdparty/zip.o: otherarch/sdcpp/thirdparty/zip.c
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

OBJS_SDTYPE := otherarch/sdcpp/sdtype_adapter.o otherarch/sdcpp/kcpp_media.o kcpp_src/kcpp_sdcpp_tokenizer.o $(OBJS_SDCOMMON)
LDFLAGS += -lm

LLAMASERVER_SRCS := tools/server/main.cpp tools/server/server.cpp tools/server/server-service.cpp tools/server/server-schema.cpp tools/server/server-chat.cpp tools/server/server-common.cpp tools/server/server-context.cpp tools/server/server-slot-sched.cpp tools/server/server-storage.cpp tools/server/server-connect.cpp tools/server/server-realtime.cpp tools/server/server-models-sched.cpp tools/server/server-http.cpp tools/server/server-models.cpp tools/server/server-queue.cpp tools/server/server-task.cpp tools/server/server-tools.cpp tools/server/server-mcp.cpp tools/server/server-decision.cpp tools/server/ui.cpp tools/server/server-stream.cpp common/subproc.cpp
COMMON_DOWNLOAD_SRCS := common/download.cpp common/hf-cache.cpp common/file-lock.cpp vendor/cpp-httplib/httplib.cpp
LLAMASERVER_COMMON_SRCS := common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS)
LLAMASERVER_CXXFLAGS := -I./tools/mtmd


#whisper objects
otherarch/whispercpp/whispercpp_default.o: otherarch/whispercpp/whisper_adapter.cpp otherarch/whispercpp/whisper.cpp kcpp_src/kcpp_backend.h otherarch/audiocpp/upstream/generated/kcpp_transcription_registry_headers.inc otherarch/audiocpp/upstream/generated/kcpp_transcription_registry_loaders.inc
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Audio.cpp sources as one integration unit.
AUDIOCPP_COMMON_BASENAMES := $(sort $(shell cd otherarch/audiocpp/upstream && find src external -type f -name '*.cpp') \
	$(shell cd otherarch/audiocpp/upstream && find src external -type f -name '*.cc') \
	$(shell cd otherarch/audiocpp/upstream && find src external -type f -name '*.c'))
AUDIOCPP_HEADER_BASENAMES := $(sort $(shell cd otherarch/audiocpp/upstream && find include src external -type f -name '*.h') \
	$(shell cd otherarch/audiocpp/upstream && find include src external -type f -name '*.hpp') \
	$(shell cd otherarch/audiocpp/upstream && find include src external -type f -name '*.inc'))

SOURCES_AUDIOCPP := $(foreach f,$(AUDIOCPP_COMMON_BASENAMES),otherarch/audiocpp/upstream/$(f))
HEADERS_AUDIOCPP := $(foreach f,$(AUDIOCPP_HEADER_BASENAMES),otherarch/audiocpp/upstream/$(f))
OBJS_AUDIOCPP := $(patsubst %.cpp,%.o,$(filter %.cpp,$(SOURCES_AUDIOCPP))) $(patsubst %.cc,%.o,$(filter %.cc,$(SOURCES_AUDIOCPP))) $(patsubst %.c,%.o,$(filter %.c,$(SOURCES_AUDIOCPP)))

AUDIOCPP_POSIX_DEFINES := -D_POSIX_C_SOURCE=200809L
ifeq ($(UNAME_S),FreeBSD)
# FreeBSD libc++ uses isascii(), which is hidden unless XSI is visible.
AUDIOCPP_POSIX_DEFINES += -D_XOPEN_SOURCE=700
endif

$(OBJS_AUDIOCPP): $(HEADERS_AUDIOCPP)
otherarch/audiocpp/upstream/external/llama_tokenizer/bpe-core.o: src/llama-vocab.h src/llama-vocab-regex.h src/unicode.h

# cJSON for audiocpp
otherarch/audiocpp/upstream/external/cJSON/cJSON.o otherarch/audiocpp/upstream/src/framework/io/json.o: Makefile
otherarch/audiocpp/upstream/src/framework/model_spec/package.o: otherarch/audiocpp/upstream/generated/model_specs.inc
otherarch/audiocpp/upstream/%.o: otherarch/audiocpp/upstream/%.cpp
	$(CXX) -DCJSON_HIDE_SYMBOLS -D_USE_INTERNAL_STRING_VIEW -DHAVE_PTHREAD=1 $(AUDIOCPP_POSIX_DEFINES) -DYAML_DECLARE_STATIC=1 -DYAML_VERSION_MAJOR=0 -DYAML_VERSION_MINOR=2 -DYAML_VERSION_PATCH=5 -DYAML_VERSION_STRING=\"0.2.5\" $(CXXFLAGS) -c $< -o $@
otherarch/audiocpp/upstream/%.o: otherarch/audiocpp/upstream/%.cc
	$(CXX) -DCJSON_HIDE_SYMBOLS -D_USE_INTERNAL_STRING_VIEW -DHAVE_PTHREAD=1 $(AUDIOCPP_POSIX_DEFINES) -DYAML_DECLARE_STATIC=1 -DYAML_VERSION_MAJOR=0 -DYAML_VERSION_MINOR=2 -DYAML_VERSION_PATCH=5 -DYAML_VERSION_STRING=\"0.2.5\" $(CXXFLAGS) -c $< -o $@
otherarch/audiocpp/upstream/%.o: otherarch/audiocpp/upstream/%.c
	$(CC) -DCJSON_HIDE_SYMBOLS $(AUDIOCPP_POSIX_DEFINES) -DYAML_DECLARE_STATIC=1 -DYAML_VERSION_MAJOR=0 -DYAML_VERSION_MINOR=2 -DYAML_VERSION_PATCH=5 -DYAML_VERSION_STRING=\"0.2.5\" $(CFLAGS) -c $< -o $@

otherarch/tts_default.o: otherarch/tts_adapter.cpp otherarch/audiocpp/upstream/generated/kcpp_tts_registry_headers.inc otherarch/audiocpp/upstream/generated/kcpp_tts_registry_loaders.inc otherarch/ttscpp/src/ttscpp.cpp otherarch/ttscpp/src/ttstokenizer.cpp otherarch/ttscpp/src/ttssampler.cpp otherarch/ttscpp/src/parler_model.cpp otherarch/ttscpp/src/dac_model.cpp otherarch/ttscpp/src/ttsutil.cpp otherarch/ttscpp/src/ttsargs.cpp otherarch/ttscpp/src/ttst5_encoder_model.cpp otherarch/ttscpp/src/phonemizer.cpp otherarch/ttscpp/src/tts_model.cpp otherarch/ttscpp/src/kokoro_model.cpp otherarch/ttscpp/src/dia_model.cpp otherarch/ttscpp/src/orpheus_model.cpp otherarch/ttscpp/src/snac_model.cpp otherarch/ttscpp/src/general_neural_audio_codec.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

otherarch/embeddings_default.o: otherarch/embeddings_adapter.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

otherarch/acestep/music_default.o: otherarch/acestep/music_adapter.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# idiotic "for easier compilation"
GPTTYPE_ADAPTER = kcpp_src/gpttype_adapter.cpp kcpp_src/kcpp_backend.h kcpp_src/model_adapter.h otherarch/otherarch.h include/llama.h otherarch/llama-util.h otherarch/llama_v2-util.h otherarch/llama_v2.cpp otherarch/llama_v3.cpp otherarch/gptj_v1.cpp otherarch/gptj_v2.cpp otherarch/gptj_v3.cpp otherarch/gpt2_v1.cpp otherarch/gpt2_v2.cpp otherarch/gpt2_v3.cpp otherarch/rwkv_v2.cpp otherarch/rwkv_v3.cpp otherarch/neox_v2.cpp otherarch/neox_v3.cpp otherarch/mpt_v3.cpp
kcpp_src/gpttype_adapter_default.o: $(GPTTYPE_ADAPTER) common/fit.h otherarch/webp_image.h vendor/tinylibwebp/src/webp/decode.h
	$(CXX) -I./vendor/tinylibwebp/src $(CXXFLAGS) -c $< -o $@

kcpp_src/kcpp_backend_failsafe.o: kcpp_src/kcpp_backend.cpp kcpp_src/kcpp_backend.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
kcpp_src/kcpp_backend_default.o: kcpp_src/kcpp_backend.cpp kcpp_src/kcpp_backend.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
kcpp_src/kcpp_backend_cublas.o: kcpp_src/kcpp_backend.cpp kcpp_src/kcpp_backend.h
	$(CXX) $(CXXFLAGS) $(CUBLAS_FLAGS) $(HIPFLAGS) -c $< -o $@
kcpp_src/kcpp_backend_vulkan.o: kcpp_src/kcpp_backend.cpp kcpp_src/kcpp_backend.h
	$(CXX) $(CXXFLAGS) $(VULKAN_FLAGS) -c $< -o $@
kcpp_src/kcpp_backend_vulkan_noavx2.o: kcpp_src/kcpp_backend.cpp kcpp_src/kcpp_backend.h
	$(CXX) $(CXXFLAGS) $(VULKAN_FLAGS) -c $< -o $@

clean:
	rm -vf $(VKGEN_CPP).tmp $(VKGEN_HPP).tmp $(VKGEN_CPP).*.spv
	rm -vf *.o ggml/src/*.o ggml/src/ggml-cpu/*.o ggml/src/ggml-cpu/tiled/*.o ggml/src/ggml-cpu/llamafile/*.o ggml/src/ggml-rpc/*.o ggml/src/ggml-blas/*.o ggml/src/ggml-vulkan/*.o ggml/src/ggml-metal/*.o src/*.o common/*.o kcpp_src/*.o otherarch/*.o otherarch/whispercpp/*.o otherarch/acestep/*.o tools/mtmd/*.o vendor/wuffs/*.o
	rm -vf main ttsmain sdmain sdmain-vulkan whispermain quantize_gguf quantize_gpt2 quantize_gptj quantize_neox quantize_mpt vulkan-shaders-gen vulkan-shaders-gen-noext gguf-split mtmd-cli mainvk fitparams embedding embeddingvk qwen3tts rpcserver llamaserver llamaservervk rpcserver.exe llamaserver.exe llamaservervk.exe qwen3tts.exe embeddingvk.exe embedding.exe fitparams.exe mainvk.exe mtmd-cli.exe gguf-split.exe vulkan-shaders-gen.exe vulkan-shaders-gen-noext.exe main.exe ttsmain.exe sdmain.exe sdmain-vulkan.exe whispermain.exe quantize_gguf.exe quantize_gptj.exe quantize_gpt2.exe quantize_neox.exe quantize_mpt.exe koboldcpp_common.dll koboldcpp_backend.def koboldcpp_backend.dll.a koboldcpp_default.dll.a koboldcpp_vulkan_shaders.dll.a koboldcpp_vulkan_noext_shaders.dll.a koboldcpp_default.dll koboldcpp_failsafe.dll koboldcpp_noavx2.dll koboldcpp_vulkan_failsafe.dll koboldcpp_cublas.dll koboldcpp_hipblas.dll koboldcpp_vulkan.dll koboldcpp_vulkan_noavx2.dll koboldcpp_vulkan_shaders.dll koboldcpp_vulkan_noext_shaders.dll koboldcpp_common.so koboldcpp_default.so koboldcpp_failsafe.so koboldcpp_macos_failsafe.so koboldcpp_noavx2.so koboldcpp_vulkan_failsafe.so koboldcpp_cublas.so koboldcpp_hipblas.so koboldcpp_vulkan.so koboldcpp_vulkan_noavx2.so koboldcpp_vulkan_shaders.so koboldcpp_vulkan_noext_shaders.so ggml/src/ggml-vulkan-shaders.cpp ggml/src/ggml-vulkan-shaders.hpp ggml/src/ggml-vulkan-shaders-noext.cpp ggml/src/ggml-vulkan-shaders-noext.hpp
	rm -vrf backend_routes
	rm -vf $(OBJS_TINYLIBWEBP) $(LIB_TINYLIBWEBP) vendor/tinylibwebp/tests/anim_smoke.exe
	rm -vrf ggml/src/ggml-cuda/*.o
	rm -vrf ggml/src/ggml-cuda/template-instances/*.o
	rm -vrf llguidance
	rm -vf otherarch/sdcpp/*.o otherarch/sdcpp/*/*.o otherarch/sdcpp/*/*/*.o otherarch/sdcpp/*/*/*/*.o otherarch/sdcpp/*.d otherarch/sdcpp/*/*.d otherarch/sdcpp/*/*/*.d otherarch/sdcpp/*/*/*/*.d
	rm -vf otherarch/sdcpp/src/api/api_templates.h

ifeq ($(OS),Windows_NT)
install:
	$(error make install is supported on Unix only; on Windows run python koboldcpp.py from the build directory)
else
install: default
	$(INSTALL) -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/share/koboldcpp/embd_res" "$(DESTDIR)$(PREFIX)/share/koboldcpp/kcpp_adapters" "$(DESTDIR)$(PREFIX)/share/koboldcpp/kcpp_src"
	$(INSTALL) -m 755 koboldcpp.py "$(DESTDIR)$(PREFIX)/share/koboldcpp/koboldcpp.py"
	$(INSTALL) -m 755 kcpp_agent.py "$(DESTDIR)$(PREFIX)/share/koboldcpp/kcpp_agent.py"
	$(INSTALL) -m 644 kcpp_src/json_to_gbnf.py "$(DESTDIR)$(PREFIX)/share/koboldcpp/kcpp_src/json_to_gbnf.py"
	$(INSTALL) -m 644 embd_res/* "$(DESTDIR)$(PREFIX)/share/koboldcpp/embd_res/"
	$(INSTALL) -m 644 kcpp_adapters/* "$(DESTDIR)$(PREFIX)/share/koboldcpp/kcpp_adapters/"
	@if [ -d kernels ]; then \
		$(INSTALL) -d "$(DESTDIR)$(PREFIX)/share/koboldcpp/kernels" && \
		$(INSTALL) -m 644 kernels/*.metal kernels/*.h "$(DESTDIR)$(PREFIX)/share/koboldcpp/kernels/" || exit 1; \
	fi
	@for lib in koboldcpp_*.so; do \
		if [ -f "$$lib" ]; then $(INSTALL) -m 755 "$$lib" "$(DESTDIR)$(PREFIX)/share/koboldcpp/$$lib" || exit 1; fi; \
	done
	ln -sf ../share/koboldcpp/koboldcpp.py "$(DESTDIR)$(PREFIX)/bin/koboldcpp"
	ln -sf ../share/koboldcpp/kcpp_agent.py "$(DESTDIR)$(PREFIX)/bin/kcpp_agent"
endif

# useful tools
main: tools/completion/main.cpp tools/completion/completion.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
mainvk: tools/completion/main.cpp tools/completion/completion.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)
fitparams: tools/fit-params/main.cpp tools/fit-params/fit-params.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)
sdmain: $(OBJS_SDCOMMON) $(OBJS_SDMAIN) build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
sdmain-vulkan: $(OBJS_SDCOMMON) $(OBJS_SDMAIN) build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)
whispermain: otherarch/whispercpp/main.cpp otherarch/whispercpp/whisper.cpp kcpp_src/kcpp_backend.h kcpp_src/kcpp_backend_default.o build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
ttsmain: tools/tts/tts.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
gguf-split: tools/gguf-split/gguf-split.cpp ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o build-info.h $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
mtmd-cli: tools/mtmd/mtmd-cli.cpp $(MTMD_CORE_OBJS) common/debug.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
embedding: examples/embedding/embedding.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) src/llama-cparams.cpp build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
embeddingvk: examples/embedding/embedding.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) src/llama-cparams.cpp build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)
ttscppmain: otherarch/ttscpp/cli/cli.cpp otherarch/ttscpp/cli/playback.cpp otherarch/ttscpp/cli/playback.h otherarch/ttscpp/cli/write_file.cpp otherarch/ttscpp/cli/write_file.h otherarch/ttscpp/cli/vad.cpp otherarch/ttscpp/cli/vad.h otherarch/ttscpp/src/ttscpp.cpp otherarch/ttscpp/src/ttstokenizer.cpp otherarch/ttscpp/src/ttssampler.cpp otherarch/ttscpp/src/parler_model.cpp otherarch/ttscpp/src/dac_model.cpp otherarch/ttscpp/src/ttsutil.cpp otherarch/ttscpp/src/ttsargs.cpp otherarch/ttscpp/src/ttst5_encoder_model.cpp otherarch/ttscpp/src/phonemizer.cpp otherarch/ttscpp/src/tts_model.cpp otherarch/ttscpp/src/kokoro_model.cpp otherarch/ttscpp/src/dia_model.cpp otherarch/ttscpp/src/orpheus_model.cpp otherarch/ttscpp/src/snac_model.cpp otherarch/ttscpp/src/general_neural_audio_codec.cpp ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
qwen3tts: otherarch/qwen3tts/q3ttsmain.cpp otherarch/qwen3tts/qwen3_tts.cpp otherarch/qwen3tts/text_tokenizer.cpp otherarch/qwen3tts/gguf_loader.cpp otherarch/qwen3tts/tts_transformer.cpp otherarch/qwen3tts/audio_tokenizer_decoder.cpp otherarch/qwen3tts/audio_tokenizer_encoder.cpp otherarch/qwen3tts/coreml_code_predictor_stub.cpp ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
rpcserver: tools/rpc/rpc-server.cpp common/arg.cpp common/preset.cpp $(COMMON_DOWNLOAD_SRCS) build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)
llamaserver: $(LLAMASERVER_SRCS) $(LLAMASERVER_COMMON_SRCS) build-info.h ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(LLAMASERVER_CXXFLAGS) $(filter-out %.h,$^) -o $@ $(LDFLAGS)
llamaservervk: $(LLAMASERVER_SRCS) $(LLAMASERVER_COMMON_SRCS) build-info.h ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o common/console.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $(LLAMASERVER_CXXFLAGS) -DGGML_USE_VULKAN $(filter-out %.h,$^) $(VULKAN_LIB) -o $@ $(LDFLAGS)

# GNU Make 4.2 (Ubuntu 20.04) lacks explicit grouped targets. The two
# outputs share a single pattern rule, even when building variants in parallel.
.PHONY: vulkan-shaders-gen
vulkan-shaders-gen: $(VKGEN_CPP) $(VKGEN_HPP)

# Regenerate when switching options in either direction without a clean build.
VKGEN_CONFIG := // kcpp shaders: bf16=$(KCPP_VULKAN_BF16_OUTPUT) adreno=$(KCPP_VULKAN_ADRENO)
ifeq ($(findstring $(VKGEN_CONFIG),$(file <$(VKGEN_HPP))),)
.PHONY: vkgen-config-changed
VKGEN_FORCE := vkgen-config-changed
endif

ggml/src/ggml-vulkan-%.cpp ggml/src/ggml-vulkan-%.hpp: $(VKGEN_DIR)/vulkan-shaders-gen.cpp kcpp_src/vulkan_offline_compiler.h $(wildcard $(VKGEN_DIR)/*.comp $(VKGEN_DIR)/*.glsl $(VKGEN_GLSLC)) Makefile $(VKGEN_FORCE)
	$(CXX) $(CXXFLAGS) $(VKGEN_FLAGS) $< -o vulkan-shaders-gen $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	./vulkan-shaders-gen.exe $(VKGEN_HPP) $(VKGEN_CPP) $(VKGEN_GLSLC) $(VKGEN_DIR)
else
	@GLSLC_BIN=$$( \
		BUNDLED_GLSLC=./$(VKGEN_GLSLC); \
		if [ -f "$$BUNDLED_GLSLC" ]; then chmod +x "$$BUNDLED_GLSLC" 2>/dev/null || true; fi; \
		if [ -n "$(LLAMA_USE_BUNDLED_GLSLC)" ]; then \
			if [ -x "$$BUNDLED_GLSLC" ] && "$$BUNDLED_GLSLC" --version >/dev/null 2>&1; then \
				echo "$$BUNDLED_GLSLC"; \
			elif command -v glslc >/dev/null 2>&1 && glslc --version >/dev/null 2>&1; then \
				echo "glslc"; \
			else \
				echo ""; \
			fi; \
		else \
			if command -v glslc >/dev/null 2>&1 && glslc --version >/dev/null 2>&1; then \
				echo "glslc"; \
			elif [ -x "$$BUNDLED_GLSLC" ] && "$$BUNDLED_GLSLC" --version >/dev/null 2>&1; then \
				echo "$$BUNDLED_GLSLC"; \
			else \
				echo ""; \
			fi; \
		fi); \
	if [ -z "$$GLSLC_BIN" ]; then \
		echo "Error: No usable glslc found. Vulkan shaders cannot be compiled!" >&2; \
		exit 1; \
	else \
		echo "Using GLSLC: $$GLSLC_BIN"; \
		./vulkan-shaders-gen $(VKGEN_HPP) $(VKGEN_CPP) "$$GLSLC_BIN" $(VKGEN_DIR); \
	fi
endif

# High-level objects are identical for every MinGW/Linux variant.  Keep these in
# one shared library; the selected low-level variant supplies the GGML, CPU ISA,
# legacy GGML and GPU symbols used by this code.
KOBOLDCPP_ENGINE_HIGHLEVEL_OBJS = kcpp_src/gpttype_adapter_default.o otherarch/whispercpp/whispercpp_default.o $(MTMD_CORE_OBJS) kcpp_src/expose.o kcpp_src/model_file_probe.o common/chat.o common/chat-tts-norm.o src/llama.o src/llama-model.o otherarch/embeddings_default.o otherarch/acestep/music_default.o otherarch/tts_default.o $(OBJS_AUDIOCPP) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o $(OBJS_SDTYPE) $(LIB_TINYLIBWEBP)

# This is the invariant subset that used to be repeated verbatim in OBJS_FULL,
# OBJS_SIMPLE, OBJS_SIMPLER and OBJS_FAILSAFE.
KOBOLDCPP_PORTABLE_SUPPORT_OBJS = src/unicode.o common/unicode-common.o src/unicode-data.o common/common.o common/common-json.o common/speculative.o src/llama-impl.o common/sampling.o common/budget.o otherarch/kcpputils.o otherarch/kcppllmutils.o tools/mtmd/mtmdaudio.o kcpp_src/hash.o
KOBOLDCPP_HIGHLEVEL_OBJS = $(KOBOLDCPP_ENGINE_HIGHLEVEL_OBJS) $(KOBOLDCPP_PORTABLE_SUPPORT_OBJS) $(filter common/llguidance.o,$(OBJS_FULL))

# These objects form the invariant part of each low-level runtime.  They remain
# beside the ISA/backend-specific objects so the variants preserve exactly the
# same compile flags and code paths as the former monolithic libraries.
KOBOLDCPP_LOWLEVEL_COMMON_OBJS = ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-cpu/ggml-repack.o ggml/src/ggml-alloc.o ggml/src/ggml-cpu/ggml-cpu-traits.o ggml/src/ggml-cpu/ggml-cpu-quants.o ggml/src/ggml-threading.o ggml/src/ggml-cpu/ggml-cpu-cpp.o ggml/src/gguf.o ggml/src/ggml-rpc/ggml-rpc.o ggml/src/ggml-rpc/transport.o $(OBJS)
KOBOLDCPP_MONOLITH_COMMON_OBJS = $(KOBOLDCPP_ENGINE_HIGHLEVEL_OBJS) ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS)

KOBOLDCPP_DEFAULT_ISA_OBJS = ggml/src/ggml-quants.o ggml/src/ggml-cpu/kcpp-quantmapper.o ggml/src/ggml-cpu/kcpp-repackmapper.o ggml/src/ggml-cpu/llamafile/sgemm.o
KOBOLDCPP_FAILSAFE_ISA_OBJS = ggml/src/ggml-quants_failsafe.o ggml/src/ggml-cpu/kcpp-quantmapper_failsafe.o ggml/src/ggml-cpu/kcpp-repackmapper_failsafe.o ggml/src/ggml-cpu/llamafile/sgemm_failsafe.o
KOBOLDCPP_NOAVX2_ISA_OBJS = ggml/src/ggml-quants_noavx2.o ggml/src/ggml-cpu/kcpp-quantmapper_noavx2.o ggml/src/ggml-cpu/kcpp-repackmapper_noavx2.o ggml/src/ggml-cpu/llamafile/sgemm_noavx2.o
KOBOLDCPP_NOAVX1_ISA_OBJS = ggml/src/ggml-quants_noavx1.o ggml/src/ggml-cpu/kcpp-quantmapper_noavx1.o ggml/src/ggml-cpu/kcpp-repackmapper_noavx1.o ggml/src/ggml-cpu/llamafile/sgemm_noavx1.o

KOBOLDCPP_DEFAULT_VARIANT_OBJS = ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3.o otherarch/ggml_v2.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_default.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_DEFAULT_ISA_OBJS)
KOBOLDCPP_FAILSAFE_VARIANT_OBJS = ggml/src/ggml_v4_failsafe.o ggml/src/ggml-cpu/ggml-cpu_v4_failsafe.o ggml/src/ggml-cpu/ggml-ops-failsafe.o ggml/src/ggml-cpu/ggml-vec-failsafe.o otherarch/ggml_v3_failsafe.o otherarch/ggml_v2_failsafe.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_failsafe.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_FAILSAFE_ISA_OBJS)
KOBOLDCPP_NOAVX2_VARIANT_OBJS = ggml/src/ggml_v4_noavx2.o ggml/src/ggml-cpu/ggml-cpu_v4_noavx2.o ggml/src/ggml-cpu/ggml-ops-noavx2.o ggml/src/ggml-cpu/ggml-vec-noavx2.o otherarch/ggml_v3_noavx2.o otherarch/ggml_v2_noavx2.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_failsafe.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_NOAVX2_ISA_OBJS)
# Keep the generated shader arrays outside the Vulkan variants.  The standard
# and no-extension banks differ, but both old-CPU variants can share the latter.
KOBOLDCPP_VULKAN_VARIANT_OBJS = ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3.o otherarch/ggml_v2.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_DEFAULT_ISA_OBJS)
KOBOLDCPP_VULKAN_NOAVX2_VARIANT_OBJS = ggml/src/ggml_v4_vulkan_noavx2.o ggml/src/ggml-cpu/ggml-cpu_v4_noavx2.o ggml/src/ggml-cpu/ggml-ops-noavx2.o ggml/src/ggml-cpu/ggml-vec-noavx2.o otherarch/ggml_v3_noavx2.o otherarch/ggml_v2_noavx2.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_vulkan_noavx2.o ggml/src/ggml-vulkan/ggml-vulkan-noext.o ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_NOAVX2_ISA_OBJS)
KOBOLDCPP_VULKAN_FAILSAFE_VARIANT_OBJS = ggml/src/ggml_v4_vulkan_failsafe.o ggml/src/ggml-cpu/ggml-cpu_v4_failsafe.o ggml/src/ggml-cpu/ggml-ops-failsafe.o ggml/src/ggml-cpu/ggml-vec-failsafe.o otherarch/ggml_v3_failsafe.o otherarch/ggml_v2_failsafe.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_vulkan_noavx2.o ggml/src/ggml-vulkan/ggml-vulkan-noext.o ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_LOWLEVEL_COMMON_OBJS) $(KOBOLDCPP_FAILSAFE_ISA_OBJS)

# Commonization currently targets the GNU/MinGW release builds.  Keep other
# platforms on their existing monolithic layout until their loaders/package
# formats are migrated explicitly.
KCPP_COMMONIZE =
ifeq ($(OS),Windows_NT)
KCPP_COMMONIZE = 1
endif
ifeq ($(UNAME_S),Linux)
KCPP_COMMONIZE = 1
endif

#generated libraries
ifeq ($(KCPP_COMMONIZE),1)

ifeq ($(OS),Windows_NT)
KCPP_VARIANT_EXPORT_FLAGS = -Wl,--exclude-libs,ALL
KCPP_BACKEND_IMPORT_LIB = koboldcpp_backend.dll.a
KCPP_DEFAULT_IMPORT_LIB = koboldcpp_default.dll.a
KCPP_BACKEND_DEF = koboldcpp_backend.def
KCPP_BACKEND_ROUTE_ROOT = backend_routes
KCPP_BACKEND_ROUTE_DLL = koboldcpp_backend.dll
KCPP_FORWARDER_AWK = kcpp_src/packaging/backend_forwarder.awk
KCPP_VULKAN_SHADER_LINK = koboldcpp_vulkan_shaders.dll.a
NM ?= nm
DLLTOOL ?= dlltool

# Build a route DLL containing only PE forwarder exports.  The real backend
# keeps its descriptive filename; koboldcpp_common imports this fixed filename
# from the selected backend-specific directory.
define KCPP_BUILD_BACKEND_FORWARDER
	mkdir -p $(KCPP_BACKEND_ROUTE_ROOT)/$(1)
	$(NM) -g --defined-only $(KCPP_DEFAULT_IMPORT_LIB) | awk -v mode=forward -v target=$(1) -f $(KCPP_FORWARDER_AWK) > $(KCPP_BACKEND_ROUTE_ROOT)/$(1)/koboldcpp_backend.def
	$(CXX) -shared -s $(KCPP_BACKEND_ROUTE_ROOT)/$(1)/koboldcpp_backend.def -o $(KCPP_BACKEND_ROUTE_ROOT)/$(1)/$(KCPP_BACKEND_ROUTE_DLL)
	rm -f $(KCPP_BACKEND_ROUTE_ROOT)/$(1)/koboldcpp_backend.def
endef

koboldcpp_default_backend: $(KOBOLDCPP_DEFAULT_VARIANT_OBJS)
	$(CXX) $(CXXFLAGS) $(KOBOLDCPP_DEFAULT_VARIANT_OBJS) -shared $(KCPP_VARIANT_EXPORT_FLAGS) -Wl,--out-implib,$(KCPP_DEFAULT_IMPORT_LIB) -o koboldcpp_default.dll $(LDFLAGS)
	$(NM) -g --defined-only $(KCPP_DEFAULT_IMPORT_LIB) | awk -v mode=import -f $(KCPP_FORWARDER_AWK) > $(KCPP_BACKEND_DEF)
	$(DLLTOOL) -d $(KCPP_BACKEND_DEF) -D $(KCPP_BACKEND_ROUTE_DLL) -l $(KCPP_BACKEND_IMPORT_LIB)
	rm -f $(KCPP_BACKEND_DEF)

# Share the Audio.cpp path prefix across its object arguments. With -l: the
# linker looks for the exact object filename under its -L search paths.
KCPP_COMMON_LINK_INPUTS = $(patsubst otherarch/audiocpp/upstream/%,-l:%,$(KOBOLDCPP_HIGHLEVEL_OBJS))

koboldcpp_common: koboldcpp_default_backend $(KOBOLDCPP_HIGHLEVEL_OBJS)
	$(CXX) -Lotherarch/audiocpp/upstream $(CXXFLAGS) $(KCPP_COMMON_LINK_INPUTS) $(KCPP_BACKEND_IMPORT_LIB) -shared -o koboldcpp_common.dll $(LDFLAGS)

KCPP_VARIANT_BUILD = $(CXX) $(CXXFLAGS) $^ -shared $(KCPP_VARIANT_EXPORT_FLAGS) -o $@.dll $(LDFLAGS)
KCPP_VULKAN_VARIANT_BUILD = $(CXX) $(CXXFLAGS) $^ $(KCPP_VULKAN_SHADER_LINK) $(VULKAN_LIB) -shared $(KCPP_VARIANT_EXPORT_FLAGS) -o $@.dll $(LDFLAGS)

koboldcpp_vulkan_shaders: ggml/src/ggml-vulkan-shaders.o
	$(CXX) $^ -shared -s -Wl,--out-implib,$(KCPP_VULKAN_SHADER_LINK) -o koboldcpp_vulkan_shaders.dll

else
KCPP_VARIANT_SONAME = koboldcpp_backend.so
KCPP_VULKAN_SHADER_LINK = ./koboldcpp_vulkan_shaders.so
koboldcpp_default_backend: $(KOBOLDCPP_DEFAULT_VARIANT_OBJS)
	$(CXX) $(CXXFLAGS) $(KOBOLDCPP_DEFAULT_VARIANT_OBJS) -shared -Wl,-soname,$(KCPP_VARIANT_SONAME) -o koboldcpp_default.so $(LDFLAGS)

koboldcpp_common: koboldcpp_default_backend $(KOBOLDCPP_HIGHLEVEL_OBJS)
	$(CXX) $(CXXFLAGS) $(KOBOLDCPP_HIGHLEVEL_OBJS) ./koboldcpp_default.so -shared -Wl,-rpath,'$$ORIGIN' -o koboldcpp_common.so $(LDFLAGS)

KCPP_VARIANT_BUILD = $(CXX) $(CXXFLAGS) $^ -shared -Wl,-soname,$(KCPP_VARIANT_SONAME) -o $@.so $(LDFLAGS)
KCPP_VULKAN_VARIANT_BUILD = $(CXX) $(CXXFLAGS) $^ $(KCPP_VULKAN_SHADER_LINK) $(VULKAN_LIB) -shared -Wl,-soname,$(KCPP_VARIANT_SONAME) -Wl,-rpath,'$$ORIGIN' -o $@.so $(LDFLAGS)

koboldcpp_vulkan_shaders: ggml/src/ggml-vulkan-shaders.o
	$(CXX) $^ -shared -s -Wl,-soname,koboldcpp_vulkan_shaders.so -o koboldcpp_vulkan_shaders.so

endif

koboldcpp_default: koboldcpp_common
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_default)
endif

koboldcpp_macos_failsafe: koboldcpp_common

ifdef FAILSAFE_BUILD
koboldcpp_failsafe: $(KOBOLDCPP_FAILSAFE_VARIANT_OBJS) | koboldcpp_common
	$(KCPP_VARIANT_BUILD)
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_failsafe)
endif
else
koboldcpp_failsafe:
	$(DONOTHING)
endif

ifdef NOAVX2_BUILD
koboldcpp_noavx2: $(KOBOLDCPP_NOAVX2_VARIANT_OBJS) | koboldcpp_common
	$(KCPP_VARIANT_BUILD)
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_noavx2)
endif
else
koboldcpp_noavx2:
	$(DONOTHING)
endif

ifdef CUBLAS_BUILD
koboldcpp_cublas: ggml/src/ggml_v4_cublas.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3_cublas.o otherarch/ggml_v2_cublas.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_cublas.o ggml/src/ggml-backend-reg_cublas.o $(CUBLAS_OBJS) $(KOBOLDCPP_MONOLITH_COMMON_OBJS) $(OBJS_FULL)
	$(CUBLAS_BUILD)
else
koboldcpp_cublas:
	$(DONOTHING)
endif

ifdef HIPBLAS_BUILD
koboldcpp_hipblas: ggml/src/ggml_v4_cublas.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3_cublas.o otherarch/ggml_v2_cublas.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_cublas.o ggml/src/ggml-backend-reg_cublas.o $(HIP_OBJS) $(KOBOLDCPP_MONOLITH_COMMON_OBJS) $(OBJS_FULL)
	$(HIPBLAS_BUILD)
else
koboldcpp_hipblas:
	$(DONOTHING)
endif

ifdef VULKAN_BUILD
koboldcpp_vulkan: $(KOBOLDCPP_VULKAN_VARIANT_OBJS) | koboldcpp_common koboldcpp_vulkan_shaders
	$(KCPP_VULKAN_VARIANT_BUILD)
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_vulkan)
endif
ifdef NOAVX2_BUILD
koboldcpp_vulkan_noavx2: $(KOBOLDCPP_VULKAN_NOAVX2_VARIANT_OBJS) | koboldcpp_common koboldcpp_vulkan_shaders
	$(KCPP_VULKAN_VARIANT_BUILD)
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_vulkan_noavx2)
endif
koboldcpp_vulkan_failsafe: $(KOBOLDCPP_VULKAN_FAILSAFE_VARIANT_OBJS) | koboldcpp_common koboldcpp_vulkan_shaders
	$(KCPP_VULKAN_VARIANT_BUILD)
ifeq ($(OS),Windows_NT)
	$(call KCPP_BUILD_BACKEND_FORWARDER,koboldcpp_vulkan_failsafe)
endif
else
koboldcpp_vulkan_noavx2:
	$(DONOTHING)
koboldcpp_vulkan_failsafe:
	$(DONOTHING)
endif
else
koboldcpp_vulkan:
	$(DONOTHING)
koboldcpp_vulkan_noavx2:
	$(DONOTHING)
koboldcpp_vulkan_failsafe:
	$(DONOTHING)
endif

else

KOBOLDCPP_COMMON_OBJS = $(KOBOLDCPP_MONOLITH_COMMON_OBJS)

koboldcpp_default: ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3.o otherarch/ggml_v2.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_default.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FULL)
	$(DEFAULT_BUILD)

koboldcpp_macos_failsafe: ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3.o otherarch/ggml_v2.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_default.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FULL)
	$(DEFAULT_BUILD)

ifdef FAILSAFE_BUILD
koboldcpp_failsafe: ggml/src/ggml_v4_failsafe.o ggml/src/ggml-cpu/ggml-cpu_v4_failsafe.o ggml/src/ggml-cpu/ggml-ops-failsafe.o ggml/src/ggml-cpu/ggml-vec-failsafe.o otherarch/ggml_v3_failsafe.o otherarch/ggml_v2_failsafe.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_failsafe.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FAILSAFE)
	$(FAILSAFE_BUILD)
else
koboldcpp_failsafe:
	$(DONOTHING)
endif

ifdef NOAVX2_BUILD
koboldcpp_noavx2: ggml/src/ggml_v4_noavx2.o ggml/src/ggml-cpu/ggml-cpu_v4_noavx2.o ggml/src/ggml-cpu/ggml-ops-noavx2.o ggml/src/ggml-cpu/ggml-vec-noavx2.o otherarch/ggml_v3_noavx2.o otherarch/ggml_v2_noavx2.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_failsafe.o ggml/src/ggml-backend-reg_default.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_SIMPLE)
	$(NOAVX2_BUILD)
else
koboldcpp_noavx2:
	$(DONOTHING)
endif

ifdef CUBLAS_BUILD
koboldcpp_cublas: ggml/src/ggml_v4_cublas.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3_cublas.o otherarch/ggml_v2_cublas.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_cublas.o ggml/src/ggml-backend-reg_cublas.o $(CUBLAS_OBJS) $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FULL)
	$(CUBLAS_BUILD)
else
koboldcpp_cublas:
	$(DONOTHING)
endif

ifdef HIPBLAS_BUILD
koboldcpp_hipblas: ggml/src/ggml_v4_cublas.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3_cublas.o otherarch/ggml_v2_cublas.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_cublas.o ggml/src/ggml-backend-reg_cublas.o $(HIP_OBJS) $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FULL)
	$(HIPBLAS_BUILD)
else
koboldcpp_hipblas:
	$(DONOTHING)
endif

ifdef VULKAN_BUILD
koboldcpp_vulkan: ggml/src/ggml_v4_vulkan.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o otherarch/ggml_v3.o otherarch/ggml_v2.o otherarch/ggml_v1.o kcpp_src/kcpp_backend_vulkan.o $(KCPP_VK_OBJECT) ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FULL)
	$(VULKAN_BUILD)
ifdef NOAVX2_BUILD
koboldcpp_vulkan_noavx2: ggml/src/ggml_v4_vulkan_noavx2.o ggml/src/ggml-cpu/ggml-cpu_v4_noavx2.o ggml/src/ggml-cpu/ggml-ops-noavx2.o ggml/src/ggml-cpu/ggml-vec-noavx2.o otherarch/ggml_v3_noavx2.o otherarch/ggml_v2_noavx2.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_vulkan_noavx2.o ggml/src/ggml-vulkan/ggml-vulkan-noext.o ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_SIMPLE)
	$(VULKAN_BUILD)
koboldcpp_vulkan_failsafe: ggml/src/ggml_v4_vulkan_failsafe.o ggml/src/ggml-cpu/ggml-cpu_v4_failsafe.o ggml/src/ggml-cpu/ggml-ops-failsafe.o ggml/src/ggml-cpu/ggml-vec-failsafe.o otherarch/ggml_v3_failsafe.o otherarch/ggml_v2_failsafe.o otherarch/ggml_v1_failsafe.o kcpp_src/kcpp_backend_vulkan_noavx2.o ggml/src/ggml-vulkan/ggml-vulkan-noext.o ggml/src/ggml-vulkan-shaders.o ggml/src/ggml-backend-reg_vulkan.o $(KOBOLDCPP_COMMON_OBJS) $(OBJS_FAILSAFE)
	$(VULKAN_BUILD)
else
koboldcpp_vulkan_noavx2:
	$(DONOTHING)
koboldcpp_vulkan_failsafe:
	$(DONOTHING)
endif
else
koboldcpp_vulkan:
	$(DONOTHING)
koboldcpp_vulkan_noavx2:
	$(DONOTHING)
koboldcpp_vulkan_failsafe:
	$(DONOTHING)
endif

endif # KCPP_COMMONIZE

# tools
quantize_gguf: tools/quantize/main.cpp tools/quantize/quantize.cpp common/imatrix-loader.cpp ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
quantize_gptj: otherarch/tools/gptj_quantize.cpp otherarch/tools/common-ggml.cpp otherarch/ggml_v3.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
quantize_gpt2: otherarch/tools/gpt2_quantize.cpp otherarch/tools/common-ggml.cpp otherarch/ggml_v3.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
quantize_neox: otherarch/tools/neox_quantize.cpp otherarch/tools/common-ggml.cpp otherarch/ggml_v3.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
quantize_mpt: otherarch/tools/mpt_quantize.cpp otherarch/tools/common-ggml.cpp otherarch/ggml_v3.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o $(MTMD_CORE_OBJS) tools/mtmd/mtmd.o tools/mtmd/mtmd-helper.o tools/mtmd/mtmd-helper-gen.o tools/mtmd/mtmd-image.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)
quantize_ace: otherarch/acestep/quantize-acestep.cpp $(MTMD_CORE_OBJS) otherarch/ggml_v3.o ggml/src/ggml.o ggml/src/ggml-cpu/ggml-cpu.o ggml/src/ggml-cpu/ggml-ops.o ggml/src/ggml-cpu/ggml-vec.o ggml/src/ggml-cpu/ggml-binops.o ggml/src/ggml-cpu/tiled/ggml-tiled.o ggml/src/ggml-cpu/tiled/ggml-tiled-kernel.o ggml/src/ggml-cpu/ggml-unops.o src/llama.o common/chat.o common/chat-tts-norm.o src/llama-model.o ggml/src/ggml-backend.o ggml/src/ggml-backend-meta.o ggml/src/ggml-backend-reg_default.o ggml/src/ggml-cpu/ggml-repack.o $(OBJS_FULL) $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)


#window simple clinfo
simplecpuinfo: kcpp_src/bin/simplecpuinfo

kcpp_src/bin/simplecpuinfo: kcpp_src/simplecpuinfo.cpp
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build-info.h:
	$(DONOTHING)

#phony for printing messages
finishedmsg:
	$(NOTIFY_MSG)
	$(DONOTHING)
