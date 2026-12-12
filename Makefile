# StreamMoE build dispatcher (POSIX / Linux). Build rules live in CMakeLists.txt;
# this Makefile mirrors build.bat for Linux/macOS (supports dynamic .so plugins
# via BUILD_SHARED_LIBS=ON + GGML_BACKEND_DL=ON + $ORIGIN RPATH).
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
#   GGML_VULKAN=ON|OFF (default OFF)
#   GGML_CUDA=ON|OFF   (default OFF)
#   GGML_CPU_ALL_VARIANTS=ON|OFF (default ON for dynamic StreamMoE/StreamMoE_dump, OFF for static)
#   STREAM_MOE_DL=ON|OFF (default ON for StreamMoE/StreamMoE_dump)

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

# Feature selection by tag (mirrors build.bat)
ifeq ($(TAG),StreamMoE)
STREAM_MOE_FEATURES ?= route_b
STREAM_MOE_DL ?= ON
else ifeq ($(TAG),StreamMoE_dump)
STREAM_MOE_FEATURES ?= route_b,prefill_export
STREAM_MOE_DL ?= ON
else ifeq ($(TAG),upstream_dump)
STREAM_MOE_FEATURES ?= prefill_export
STREAM_MOE_DL ?= OFF
else
STREAM_MOE_FEATURES ?= route_b
STREAM_MOE_DL ?= OFF
endif

ifeq ($(STREAM_MOE_DL),ON)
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
CMAKE_CUDA_ARCHITECTURES ?=
LLAMA_BUILD_TOOLS ?= ON

LLAMA_TARGETS := llama \
	$(if $(filter OFF,$(GGML_CPU_ALL_VARIANTS)),ggml-cpu,) \
	$(if $(filter ON,$(GGML_CUDA)),ggml-cuda,) \
	$(if $(filter ON,$(GGML_VULKAN)),ggml-vulkan,) \
	$(if $(filter ON,$(LLAMA_BUILD_TOOLS)),llama-cli llama-server,)

.PHONY: apply-patches llamalibs test convert clean help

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
		-DBUILD_SHARED_LIBS=$(STREAM_MOE_SHARED) \
		-DGGML_BACKEND_DL=$(STREAM_MOE_BACKEND_DL) \
		-DGGML_CPU_ALL_VARIANTS=$(GGML_CPU_ALL_VARIANTS) \
		-DGGML_NATIVE=$(STREAM_MOE_NATIVE) \
		-DCMAKE_INSTALL_RPATH='$$ORIGIN' \
		-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
		-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=$(LLAMA_BUILD_TOOLS) \
		-DLLAMA_ALL_WARNINGS=OFF -DLLAMA_CURL=OFF -DGGML_OPENMP=ON \
		-DGGML_VULKAN=$(GGML_VULKAN) -DGGML_CUDA=$(GGML_CUDA) \
		$(if $(CMAKE_CUDA_ARCHITECTURES),-DCMAKE_CUDA_ARCHITECTURES="$(CMAKE_CUDA_ARCHITECTURES)",) \
		-DSTREAM_MOE_FEATURES="$(STREAM_MOE_FEATURES)"
	$(CMAKE) --build $(LLAMA_BUILD) -j $(NPROC) --target $(LLAMA_TARGETS)
	@echo "[+] llamalibs done for tag $(TAG) (shared=$(STREAM_MOE_SHARED), dl=$(STREAM_MOE_BACKEND_DL))"

test:
	@if command -v node >/dev/null 2>&1; then node scripts/check_tensor_data.js; fi
	@test -f $(LLAMA_BUILD)/bin/libllama.so -o -f $(LLAMA_BUILD)/src/libllama.a || { echo "[-] run: make llamalibs TAG=$(TAG) first"; exit 1; }
	$(CMAKE) -S . -B $(BUILD)/cmake -G "$(GENERATOR)" -DCMAKE_BUILD_TYPE=Release \
		-DLLAMA_BUILD_DIR=$(abspath $(LLAMA_BUILD))
	$(CMAKE) --build $(BUILD)/cmake -j $(NPROC) --target test_async_dio_engine test_moe_loader test_profiler test_scheduler test_slot test_mix_plan test_scatter_plan test_device_cuda
	@if ls $(LLAMA_BUILD)/bin/lib*.so* >/dev/null 2>&1; then cp -a $(LLAMA_BUILD)/bin/lib*.so* $(BUILD)/bin/; fi
	ctest --test-dir $(BUILD)/cmake --output-on-failure
	@echo "[+] All unit tests passed for tag $(TAG)"

convert:
	@test -f $(LLAMA_BUILD)/bin/libllama.so -o -f $(LLAMA_BUILD)/src/libllama.a || { echo "[-] run: make llamalibs TAG=$(TAG) first"; exit 1; }
	$(CMAKE) -S . -B $(BUILD)/cmake -G "$(GENERATOR)" -DCMAKE_BUILD_TYPE=Release \
		-DLLAMA_BUILD_DIR=$(abspath $(LLAMA_BUILD))
	$(CMAKE) --build $(BUILD)/cmake -j $(NPROC) --target stream_moe_convert
	@if ls $(LLAMA_BUILD)/bin/lib*.so* >/dev/null 2>&1; then cp -a $(LLAMA_BUILD)/bin/lib*.so* $(BUILD)/bin/; fi
	@echo "[+] converter built: $(BUILD)/bin/stream_moe_convert"

clean:
	@rm -rf build
	@echo "[+] Clean complete."

help:
	@echo "make apply-patches | llamalibs | test | convert | clean  [TAG=StreamMoE] [GGML_VULKAN=ON] [GGML_CUDA=ON] [CMAKE_CUDA_ARCHITECTURES=60]"
