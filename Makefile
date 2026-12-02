# Betelgeuse Makefile
# Convenience wrapper around CMake for building the engine.

SHELL := /bin/bash
BUILD_DIR ?= build
JOBS ?= $(shell nproc)
EXTRA_CMAKE_ARGS ?=

CMAKE_CONFIGURE_ARGS ?= \
	-S . -B $(BUILD_DIR) \
	-DCMAKE_BUILD_TYPE=Release \
	-DGGML_CUDA=ON \
	-DGGML_CUDA_FA=ON \
	-DGGML_CUDA_GRAPHS=ON \
	-DGGML_CUDA_ARCHITECTURES=86 \
	-DCMAKE_CUDA_ARCHITECTURES=86 \
	-DGGML_NATIVE=ON \
	-DLLAMA_BUILD_INKLING2_ENGINE=ON \
	-DLLAMA_BUILD_SERVER=ON \
	-DLLAMA_BUILD_TESTS=OFF \
	-DLLAMA_BUILD_EXAMPLES=OFF \
	-DLLAMA_USE_PREBUILT_UI=OFF \
	-DLLAMA_BUILD_UI=OFF \
	$(EXTRA_CMAKE_ARGS)

.PHONY: help configure build clean

help:
	@printf "Targets:\n"
	@printf "  make configure  Configure CMake build in $(BUILD_DIR)/\n"
	@printf "  make build      Build bel-server, bel-cli, and llama-ink2\n"
	@printf "  make clean      Remove $(BUILD_DIR)/\n"
	@printf "\nCommon variables:\n"
	@printf "  BUILD_DIR=$(BUILD_DIR)\n"
	@printf "  JOBS=$(JOBS)\n"
	@printf "  EXTRA_CMAKE_ARGS=\"$(EXTRA_CMAKE_ARGS)\"\n"

configure:
	cmake $(CMAKE_CONFIGURE_ARGS)

build: configure
	cmake --build $(BUILD_DIR) --target bel-server bel-cli llama-ink2 -j$(JOBS)

clean:
	rm -rf "$(BUILD_DIR)"
