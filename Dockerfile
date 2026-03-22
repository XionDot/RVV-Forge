# RVV-Forge build and test container
# Provides riscv64 cross-compiler + QEMU user-mode for testing on macOS/x86
#
# Usage:
#   docker build -t rvv-forge .
#   docker run --rm rvv-forge make test-rvv
#   docker run --rm rvv-forge make bench

FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-riscv64-linux-gnu \
    g++-riscv64-linux-gnu \
    binutils-riscv64-linux-gnu \
    qemu-user \
    qemu-user-binfmt \
    make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /rvv-forge
COPY . .

# Default: build everything
RUN make CROSS=riscv64-linux-gnu- all
