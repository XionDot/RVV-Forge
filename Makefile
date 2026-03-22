# RVV-Forge Makefile
# Cross-compile for RISC-V with Vector extension support

# Toolchain (override with: make CROSS=riscv64-unknown-linux-gnu-)
CROSS   ?= riscv64-linux-gnu-
CC       = $(CROSS)gcc
AS       = $(CROSS)gcc
ARCH     = rv64gcv_zfh
CFLAGS   = -march=$(ARCH) -mabi=lp64d -O2 -Wall -Wextra -Iinclude
ASFLAGS  = -march=$(ARCH) -mabi=lp64d
LDFLAGS  = -lm -static

# QEMU for running tests (override if needed)
QEMU    ?= qemu-riscv64
QEMU_FLAGS ?= -cpu rv64,v=true,vlen=256,zfh=true

# Sources
KERNEL_S    = src/kernels/q4_gemm_inner.s
KERNEL_V2_S = src/kernels/q4_gemm_inner_v2.s
KERNEL_V3_S = src/kernels/q4_gemm_inner_v3.s
RMSNORM_S   = src/kernels/rmsnorm.s
ROPE_S      = src/kernels/rope.s
SILU_S      = src/kernels/silu.s
WRAPPER_C = src/quant_gemm.c
BENCH_C   = bench/bench_quant_gemm.c
TEST_RVV_C = test/test_q4_gemm_rvv.c

# Outputs
BUILD_DIR = build
BENCH_BIN = $(BUILD_DIR)/bench_quant_gemm
TEST_REF_BIN = $(BUILD_DIR)/test_q4_gemm_ref
TEST_RVV_BIN = $(BUILD_DIR)/test_q4_gemm_rvv
TEST_RMSNORM_REF_BIN = $(BUILD_DIR)/test_rmsnorm_ref
TEST_RMSNORM_RVV_BIN = $(BUILD_DIR)/test_rmsnorm_rvv
TEST_ROPE_REF_BIN = $(BUILD_DIR)/test_rope_ref
TEST_ROPE_RVV_BIN = $(BUILD_DIR)/test_rope_rvv
TEST_SILU_REF_BIN = $(BUILD_DIR)/test_silu_ref
TEST_SILU_RVV_BIN = $(BUILD_DIR)/test_silu_rvv

.PHONY: all clean bench test test-ref test-rvv test-rmsnorm-ref test-rmsnorm-rvv test-rope-ref test-rope-rvv test-silu-ref test-silu-rvv

all: $(BENCH_BIN) $(TEST_RVV_BIN) $(TEST_RMSNORM_RVV_BIN) $(TEST_ROPE_RVV_BIN) $(TEST_SILU_RVV_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# ---- Object files ----

$(BUILD_DIR)/q4_gemm_inner.o: $(KERNEL_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/q4_gemm_inner_v2.o: $(KERNEL_V2_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/q4_gemm_inner_v3.o: $(KERNEL_V3_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/quant_gemm.o: $(WRAPPER_C) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_quant_gemm.o: $(BENCH_C) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_q4_gemm_rvv.o: $(TEST_RVV_C) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/rmsnorm.o: $(RMSNORM_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/test_rmsnorm_rvv.o: test/test_rmsnorm_rvv.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/rope.o: $(ROPE_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/test_rope_rvv.o: test/test_rope_rvv.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/silu.o: $(SILU_S) | $(BUILD_DIR)
	$(AS) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/test_silu_rvv.o: test/test_silu_rvv.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

# ---- Binaries ----

$(BENCH_BIN): $(BUILD_DIR)/q4_gemm_inner.o $(BUILD_DIR)/q4_gemm_inner_v2.o $(BUILD_DIR)/q4_gemm_inner_v3.o $(BUILD_DIR)/quant_gemm.o $(BUILD_DIR)/bench_quant_gemm.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_RVV_BIN): $(BUILD_DIR)/q4_gemm_inner.o $(BUILD_DIR)/q4_gemm_inner_v2.o $(BUILD_DIR)/q4_gemm_inner_v3.o $(BUILD_DIR)/test_q4_gemm_rvv.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# ---- RMSNorm RVV binary ----

$(TEST_RMSNORM_RVV_BIN): $(BUILD_DIR)/rmsnorm.o $(BUILD_DIR)/test_rmsnorm_rvv.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# ---- RoPE RVV binary ----

$(TEST_ROPE_RVV_BIN): $(BUILD_DIR)/rope.o $(BUILD_DIR)/test_rope_rvv.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# ---- SiLU RVV binary ----

$(TEST_SILU_RVV_BIN): $(BUILD_DIR)/silu.o $(BUILD_DIR)/test_silu_rvv.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# ---- Host-native reference tests (no cross-compiler needed) ----

$(TEST_REF_BIN): test/test_q4_gemm_ref.c | $(BUILD_DIR)
	cc -O2 -Wall -Wextra -o $@ $< -lm

$(TEST_RMSNORM_REF_BIN): test/test_rmsnorm_ref.c | $(BUILD_DIR)
	cc -O2 -Wall -Wextra -o $@ $< -lm

$(TEST_ROPE_REF_BIN): test/test_rope_ref.c | $(BUILD_DIR)
	cc -O2 -Wall -Wextra -o $@ $< -lm

$(TEST_SILU_REF_BIN): test/test_silu_ref.c | $(BUILD_DIR)
	cc -O2 -Wall -Wextra -o $@ $< -lm

# ---- Test targets ----

# Run reference tests natively on host (macOS/Linux)
test-ref: $(TEST_REF_BIN) $(TEST_RMSNORM_REF_BIN) $(TEST_ROPE_REF_BIN) $(TEST_SILU_REF_BIN)
	./$(TEST_REF_BIN)
	./$(TEST_RMSNORM_REF_BIN)
	./$(TEST_ROPE_REF_BIN)
	./$(TEST_SILU_REF_BIN)

# Run assembly integration tests via QEMU
test-rvv: $(TEST_RVV_BIN) $(TEST_RMSNORM_RVV_BIN) $(TEST_ROPE_RVV_BIN) $(TEST_SILU_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_RMSNORM_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_ROPE_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_SILU_RVV_BIN)

# Run RMSNorm reference test natively
test-rmsnorm-ref: $(TEST_RMSNORM_REF_BIN)
	./$(TEST_RMSNORM_REF_BIN)

# Run RMSNorm RVV integration test via QEMU
test-rmsnorm-rvv: $(TEST_RMSNORM_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_RMSNORM_RVV_BIN)

# Run RoPE reference test natively
test-rope-ref: $(TEST_ROPE_REF_BIN)
	./$(TEST_ROPE_REF_BIN)

# Run RoPE RVV integration test via QEMU
test-rope-rvv: $(TEST_ROPE_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_ROPE_RVV_BIN)

# Run SiLU reference test natively
test-silu-ref: $(TEST_SILU_REF_BIN)
	./$(TEST_SILU_REF_BIN)

# Run SiLU RVV integration test via QEMU
test-silu-rvv: $(TEST_SILU_RVV_BIN)
	$(QEMU) $(QEMU_FLAGS) ./$(TEST_SILU_RVV_BIN)

# Run all tests
test: test-ref test-rvv

# ---- Benchmark ----

bench: $(BENCH_BIN)
	@echo "Run on RISC-V hardware or via QEMU:"
	@echo "  $(QEMU) $(QEMU_FLAGS) ./$(BENCH_BIN) [M] [N] [K] [iters]"
	@echo "  $(QEMU) $(QEMU_FLAGS) ./$(BENCH_BIN) 4 64 128 100"

clean:
	rm -rf $(BUILD_DIR)
