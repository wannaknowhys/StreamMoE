# StreamMoE build dispatcher (POSIX / Linux). Build rules live in CMakeLists.txt;
# this Makefile mirrors build.bat for Linux/macOS (supports dynamic .so plugins
# via BUILD_SHARED_LIBS=ON + GGML_BACKEND_DL=ON + $ORIGIN RPATH, as well as
# pure-LLVM static musl CPU builds via STREAM_MOE_STATIC_MUSL=ON).
#
# Targets:
#   make apply-patches        - Apply StreamMoE patches to third_party/llama.cpp (idempotent)
#   make llamalibs [TAG=...]  - Build vendored libllama + llama-cli + llama-server
#   make test      [TAG=...]  - Run check_tensor_data + build & run all unit tests
#   make convert   [TAG=...]  - Build stream_moe_convert
#   make clean                - Remove build/
#
# Env overrides:
#   TAG=StreamMoE (default; main aliases to StreamMoE) | StreamMoE_dump | upstream_dump
#   STREAM_MOE_STATIC_MUSL=ON|OFF (default OFF; pure-LLVM static musl CPU build, x86-64-v3 AVX2 baseline)
#   GGML_VULKAN=ON|OFF (default OFF)
#   GGML_CUDA=ON|OFF   (default OFF)
#   GGML_OPENMP=ON|OFF (default ON; defaults to OFF when STREAM_MOE_STATIC_MUSL=ON)
#   GGML_CPU_ALL_VARIANTS=ON|OFF (default ON for dynamic StreamMoE/StreamMoE_dump, OFF for static)
#   STREAM_MOE_DL=ON|OFF (default ON for StreamMoE/StreamMoE_dump)
#   CMAKE_C_COMPILER / CMAKE_CXX_COMPILER / CMAKE_CUDA_HOST_COMPILER
#   CMAKE_EXE_LINKER_FLAGS / CMAKE_SHARED_LINKER_FLAGS

TAG ?= StreamMoE
ifeq ($(TAG),main)
TAG := StreamMoE
endif

BUILD := build/$(TAG)
LLAMA_BUILD := $(BUILD)/llama-build
CMAKE ?= cmake
NINJA := $(shell command -v ninja 2>/dev/null)
GENERATOR ?= $(if $(NINJA),Ninja,Unix Makefiles)
NPROC := $(shell nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)

STREAM_MOE_STATIC_MUSL ?= OFF

# Feature selection by tag (mirrors build.bat)
ifeq ($(TAG),StreamMoE)
STREAM_MOE_FEATURES ?= route_b
STREAM_MOE_DL ?= ON
else ifeq ($(TAG),StreamMoE_dump)
STREAM_MOE_FEATURES ?= route_b,tensor_dump
STREAM_MOE_DL ?= ON
else ifeq ($(TAG),upstream_dump)
STREAM_MOE_FEATURES ?= tensor_dump
STREAM_MOE_DL ?= OFF
else
STREAM_MOE_FEATURES ?= route_b
STREAM_MOE_DL ?= OFF
endif

# Pure-LLVM static musl CPU mode (Alpine Linux: clang + lld + compiler-rt +
# libc++.a + libc++abi.a + libunwind.a + liburing.a + musl libc.a).
# Static musl does not support dlopen(), so dynamic plugins and GPU backends
# are disabled and ggml-cpu uses its native pthread threadpool (GGML_OPENMP=OFF).
ifeq ($(STREAM_MOE_STATIC_MUSL),ON)
STREAM_MOE_DL := OFF
STREAM_MOE_SHARED := OFF
STREAM_MOE_BACKEND_DL := OFF
STREAM_MOE_NATIVE := OFF
GGML_CPU_ALL_VARIANTS := OFF
GGML_VULKAN := OFF
GGML_CUDA := OFF
GGML_OPENMP ?= OFF
LLAMA_OPENSSL ?= OFF
CMAKE_C_COMPILER ?= clang
CMAKE_CXX_COMPILER ?= clang++
CMAKE_AR ?= $(shell command -v llvm-ar 2>/dev/null)
CMAKE_RANLIB ?= $(shell command -v llvm-ranlib 2>/dev/null)
CMAKE_CXX_FLAGS ?= -stdlib=libc++
CMAKE_EXE_LINKER_FLAGS ?= -static -fuse-ld=lld -stdlib=libc++ --rtlib=compiler-rt --unwindlib=libunwind -s
CMAKE_CXX_STANDARD_LIBRARIES ?= -lc++ -lc++abi -lunwind
# x86-64-v3 (AVX2 + FMA + F16C + BMI2) baseline for portable CPU-only Linux releases.
STREAM_MOE_CPU_FLAGS ?= -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON
else ifeq ($(STREAM_MOE_DL),ON)
STREAM_MOE_SHARED ?= ON
STREAM_MOE_BACKEND_DL ?= ON
STREAM_MOE_NATIVE ?= OFF
GGML_CPU_ALL_VARIANTS ?= ON
else
STREAM_MOE_SHARED ?= OFF
STREAM_MOE_BACKEND_DL ?= OFF
STREAM_MOE_NATIVE ?= ON
GGML_CPU_ALL_VARIANTS ?= OFF
endif

GGML_VULKAN ?= OFF
GGML_CUDA ?= OFF
GGML_OPENMP ?= ON
LLAMA_OPENSSL ?=
CMAKE_CUDA_ARCHITECTURES ?=
CMAKE_CUDA_HOST_COMPILER ?=
CMAKE_C_COMPILER ?=
CMAKE_CXX_COMPILER ?=
CMAKE_AR ?=
CMAKE_RANLIB ?=
CMAKE_CXX_FLAGS ?=
CMAKE_EXE_LINKER_FLAGS ?=
CMAKE_SHARED_LINKER_FLAGS ?=
CMAKE_CXX_STANDARD_LIBRARIES ?=
STREAM_MOE_CPU_FLAGS ?=
LLAMA_BUILD_TOOLS ?= ON
LLAMA_BUILD_TESTS ?= OFF
LLAMA_BUILD_LIBRESSL ?= $(if $(filter ON,$(LLAMA_BUILD_TOOLS)),ON,OFF)

COMMON_CMAKE_ARGS := \
	$(if $(CMAKE_C_COMPILER),-DCMAKE_C_COMPILER="$(CMAKE_C_COMPILER)",) \
	$(if $(CMAKE_CXX_COMPILER),-DCMAKE_CXX_COMPILER="$(CMAKE_CXX_COMPILER)",) \
	$(if $(CMAKE_AR),-DCMAKE_AR="$(CMAKE_AR)",) \
	$(if $(CMAKE_RANLIB),-DCMAKE_RANLIB="$(CMAKE_RANLIB)",) \
	$(if $(CMAKE_CXX_FLAGS),-DCMAKE_CXX_FLAGS="$(CMAKE_CXX_FLAGS)",) \
	$(if $(CMAKE_EXE_LINKER_FLAGS),-DCMAKE_EXE_LINKER_FLAGS="$(CMAKE_EXE_LINKER_FLAGS)",) \
	$(if $(CMAKE_SHARED_LINKER_FLAGS),-DCMAKE_SHARED_LINKER_FLAGS="$(CMAKE_SHARED_LINKER_FLAGS)",) \
	$(if $(CMAKE_CXX_STANDARD_LIBRARIES),-DCMAKE_CXX_STANDARD_LIBRARIES="$(CMAKE_CXX_STANDARD_LIBRARIES)",)

LLAMA_TARGETS := llama \
	$(if $(filter OFF,$(GGML_CPU_ALL_VARIANTS)),ggml-cpu,) \
	$(if $(filter ON,$(GGML_CUDA)),ggml-cuda,) \
	$(if $(filter ON,$(GGML_VULKAN)),ggml-vulkan,) \
	$(if $(filter ON,$(LLAMA_BUILD_TOOLS)),llama-cli llama-server,)

.PHONY: apply-patches llamalibs toy-archs test convert clean help

apply-patches:
	@for p in patches/streammoe-macros.patch patches/tsc_timer.patch patches/route-b-inject.patch; do \
		if git -C third_party/llama.cpp apply --reverse --check "../../$$p" 2>/dev/null; then \
			echo "[=] Patch already applied: $$p"; \
		else \
			echo "[+] Applying patch: $$p"; \
			git -C third_party/llama.cpp apply "../../$$p"; \
		fi; \
	done

llamalibs: apply-patches
	@mkdir -p $(LLAMA_BUILD)
	$(CMAKE) -S third_party/llama.cpp -B $(LLAMA_BUILD) -G "$(GENERATOR)" \
		-DCMAKE_BUILD_TYPE=Release \
		$(COMMON_CMAKE_ARGS) \
		-DBUILD_SHARED_LIBS=$(STREAM_MOE_SHARED) \
		-DGGML_BACKEND_DL=$(STREAM_MOE_BACKEND_DL) \
		-DGGML_CPU_ALL_VARIANTS=$(GGML_CPU_ALL_VARIANTS) \
		-DGGML_NATIVE=$(STREAM_MOE_NATIVE) \
		$(STREAM_MOE_CPU_FLAGS) \
		-DCMAKE_INSTALL_RPATH='$$ORIGIN' \
		-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
		-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=$(LLAMA_BUILD_TESTS) -DLLAMA_BUILD_TOOLS=$(LLAMA_BUILD_TOOLS) \
		-DLLAMA_BUILD_LIBRESSL=$(LLAMA_BUILD_LIBRESSL) -DLIBRESSL_APPS=OFF -DLIBRESSL_TESTS=OFF \
		-DLLAMA_ALL_WARNINGS=OFF -DLLAMA_CURL=OFF \
		$(if $(LLAMA_OPENSSL),-DLLAMA_OPENSSL=$(LLAMA_OPENSSL),) \
		-DGGML_OPENMP=$(GGML_OPENMP) \
		-DGGML_VULKAN=$(GGML_VULKAN) -DGGML_CUDA=$(GGML_CUDA) \
		$(if $(CMAKE_CUDA_ARCHITECTURES),-DCMAKE_CUDA_ARCHITECTURES="$(CMAKE_CUDA_ARCHITECTURES)",) \
		$(if $(CMAKE_CUDA_HOST_COMPILER),-DCMAKE_CUDA_HOST_COMPILER="$(CMAKE_CUDA_HOST_COMPILER)",) \
		-DSTREAM_MOE_FEATURES="$(STREAM_MOE_FEATURES)"
	$(CMAKE) --build $(LLAMA_BUILD) -j $(NPROC) --target $(LLAMA_TARGETS)
	@echo "[+] llamalibs done for tag $(TAG) (shared=$(STREAM_MOE_SHARED), dl=$(STREAM_MOE_BACKEND_DL), static_musl=$(STREAM_MOE_STATIC_MUSL))"

toy-archs: apply-patches
	@mkdir -p $(LLAMA_BUILD)
	$(CMAKE) -S third_party/llama.cpp -B $(LLAMA_BUILD) -G "$(GENERATOR)" \
		-DCMAKE_BUILD_TYPE=Release \
		$(COMMON_CMAKE_ARGS) \
		-DBUILD_SHARED_LIBS=$(STREAM_MOE_SHARED) \
		-DGGML_BACKEND_DL=$(STREAM_MOE_BACKEND_DL) \
		-DGGML_CPU_ALL_VARIANTS=$(GGML_CPU_ALL_VARIANTS) \
		-DGGML_NATIVE=$(STREAM_MOE_NATIVE) \
		$(STREAM_MOE_CPU_FLAGS) \
		-DCMAKE_INSTALL_RPATH='$$ORIGIN' \
		-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
		-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=$(LLAMA_BUILD_TOOLS) \
		-DLLAMA_BUILD_LIBRESSL=$(LLAMA_BUILD_LIBRESSL) -DLIBRESSL_APPS=OFF -DLIBRESSL_TESTS=OFF \
		-DLLAMA_ALL_WARNINGS=OFF -DLLAMA_CURL=OFF \
		$(if $(LLAMA_OPENSSL),-DLLAMA_OPENSSL=$(LLAMA_OPENSSL),) \
		-DGGML_OPENMP=$(GGML_OPENMP) \
		-DGGML_VULKAN=$(GGML_VULKAN) -DGGML_CUDA=$(GGML_CUDA) \
		$(if $(CMAKE_CUDA_ARCHITECTURES),-DCMAKE_CUDA_ARCHITECTURES="$(CMAKE_CUDA_ARCHITECTURES)",) \
		$(if $(CMAKE_CUDA_HOST_COMPILER),-DCMAKE_CUDA_HOST_COMPILER="$(CMAKE_CUDA_HOST_COMPILER)",) \
		-DSTREAM_MOE_FEATURES="$(STREAM_MOE_FEATURES)"
	$(CMAKE) --build $(LLAMA_BUILD) -j $(NPROC) --target test-llama-archs
	@echo "[+] test-llama-archs built: $(LLAMA_BUILD)/bin/test-llama-archs"

test:
	@if command -v node >/dev/null 2>&1; then node scripts/check_tensor_data.js; fi
	@test -f $(LLAMA_BUILD)/bin/libllama.so -o -f $(LLAMA_BUILD)/src/libllama.a || { echo "[-] run: make llamalibs TAG=$(TAG) first"; exit 1; }
	$(CMAKE) -S . -B $(BUILD)/cmake -G "$(GENERATOR)" -DCMAKE_BUILD_TYPE=Release \
		$(COMMON_CMAKE_ARGS) \
		-DSTREAM_MOE_OPENMP=$(GGML_OPENMP) \
		-DLLAMA_BUILD_DIR=$(abspath $(LLAMA_BUILD))
	$(CMAKE) --build $(BUILD)/cmake -j $(NPROC) --target test_async_dio_engine test_moe_loader test_profiler test_scheduler test_slot test_mix_plan test_scatter_plan test_device_cuda
	@if ls $(LLAMA_BUILD)/bin/lib*.so* >/dev/null 2>&1; then cp -a $(LLAMA_BUILD)/bin/lib*.so* $(BUILD)/bin/; fi
	ctest --test-dir $(BUILD)/cmake --output-on-failure
	@echo "[+] All unit tests passed for tag $(TAG)"

convert:
	@test -f $(LLAMA_BUILD)/bin/libllama.so -o -f $(LLAMA_BUILD)/src/libllama.a || { echo "[-] run: make llamalibs TAG=$(TAG) first"; exit 1; }
	$(CMAKE) -S . -B $(BUILD)/cmake -G "$(GENERATOR)" -DCMAKE_BUILD_TYPE=Release \
		$(COMMON_CMAKE_ARGS) \
		-DSTREAM_MOE_OPENMP=$(GGML_OPENMP) \
		-DLLAMA_BUILD_DIR=$(abspath $(LLAMA_BUILD))
	$(CMAKE) --build $(BUILD)/cmake -j $(NPROC) --target stream_moe_convert
	@if ls $(LLAMA_BUILD)/bin/lib*.so* >/dev/null 2>&1; then cp -a $(LLAMA_BUILD)/bin/lib*.so* $(BUILD)/bin/; fi
	@echo "[+] converter built: $(BUILD)/bin/stream_moe_convert"

clean:
	@rm -rf build
	@echo "[+] Clean complete."

help:
	@echo "make apply-patches | llamalibs | test | convert | clean  [TAG=StreamMoE] [STREAM_MOE_STATIC_MUSL=ON] [GGML_VULKAN=ON] [GGML_CUDA=ON] [CMAKE_CUDA_ARCHITECTURES=60]"
