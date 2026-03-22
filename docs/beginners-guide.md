# RVV-Forge Beginner's Guide

## What is this project?

Imagine you have a really smart robot (an AI model like ChatGPT) that lives in a huge building (a powerful GPU server). This project is about shrinking that robot small enough to fit in a shoebox (a tiny, cheap computer chip called RISC-V).

## The key concepts, one by one

### 1. What is an LLM?

A Large Language Model is a program that predicts the next word in a sentence. It does this by running your input through many layers of math. Each layer is basically a giant grid of numbers (a matrix) that gets multiplied with your input.

Think of it like a chain of filters. Your words go in one end, pass through hundreds of filters, and a new word comes out the other end. Repeat that to get a full response.

### 2. What is a matrix multiplication?

A matrix is just a grid of numbers, like a spreadsheet.

```
Matrix A        Matrix B        Result C
[1, 2, 3]      [7,  8]         [58,  64]
[4, 5, 6]  x   [9, 10]    =    [139, 154]
                [11, 12]
```

You multiply rows of A by columns of B, adding up the products. An LLM does this millions of times per second with grids that have thousands of rows and columns.

### 3. What is quantization?

An LLM might have 7 billion numbers (called weights/parameters). Normally each one takes 16 bits of storage (FP16). That's about 14 gigabytes of memory.

Quantization is like compressing a photo. Instead of storing each weight as a 16-bit number, we squeeze it down to just 4 bits. That cuts memory from 14GB to about 3.5GB. You lose a tiny bit of quality (like a slightly blurry photo), but it's good enough.

**Q4_0 format specifically:**
- Each weight is stored as a tiny number from 0 to 15 (fits in 4 bits)
- Two weights are crammed into one byte (a byte = 8 bits, so 4+4 fits perfectly)
- A "scale" number tells you how to stretch those tiny values back to real-sized numbers
- Formula: `real_weight = (tiny_value - 8) * scale`

### 4. What is RISC-V?

Most computers use chip designs from Intel (x86) or ARM. These are proprietary, meaning companies pay licensing fees to use them.

RISC-V is an open-source chip design. Anyone can build a RISC-V processor without paying anyone. Think of it like Linux vs Windows, but for hardware instead of software.

Right now RISC-V chips are cheap but not very powerful. They're found in small developer boards costing $10-50.

### 5. What are vector instructions (RVV)?

Normal instructions process one number at a time:
```
add 3 + 5 = 8          (one operation)
```

Vector instructions process many numbers at once:
```
add [3,7,2,9] + [5,1,4,6] = [8,8,6,15]    (four operations in one step!)
```

RVV (RISC-V Vector extension) lets RISC-V chips do this. At VLEN=256, the chip can process 8 floats or 16 half-floats in a single instruction. This is what makes matrix multiplication fast.

### 6. What is assembly language?

Code goes through levels of abstraction:

```
Python (easiest to write, slowest)
    "multiply these matrices"

C code (medium, fast)
    for loops with multiply-add operations

Assembly (hardest, fastest)
    exact CPU instructions, register by register
```

Assembly gives you direct control over the processor. You decide exactly which data goes in which register, when loads happen, and how operations overlap. It's tedious but lets you squeeze out maximum performance.

We write in assembly because for this specific operation (the hot inner loop), every nanosecond matters. It runs billions of times.

### 7. What does our kernel actually do?

Step by step, for each output element:

```
1. LOAD a packed byte from the weight matrix
   [byte = 0x9A, which contains two weights: 0xA and 0x9]

2. UNPACK the two 4-bit weights
   [low  = 0xA = 10]
   [high = 0x9 = 9]

3. SUBTRACT the zero-point (8) to get signed values
   [low  = 10 - 8 = +2]
   [high = 9  - 8 = +1]

4. CONVERT integers to floating point numbers
   [low  = 2.0]
   [high = 1.0]

5. MULTIPLY by the scale factor to get real-sized weights
   [low  = 2.0 * 0.5 = 1.0]
   [high = 1.0 * 0.5 = 0.5]

6. MULTIPLY by the activation (input) and ADD to accumulator
   [acc += input_even * 1.0 + input_odd * 0.5]

7. REPEAT for all weight pairs along the K dimension

8. STORE the final accumulated result
```

The magic is that with vector instructions, steps 1-6 happen for 8 columns simultaneously, not one at a time.

### 8. What is QEMU?

We develop on a MacBook (ARM chip), but the code is for RISC-V chips. QEMU is an emulator that pretends to be a RISC-V computer. It runs our code as if it were on real RISC-V hardware.

It's like testing a PlayStation game on your PC using an emulator. It works, but it's slower than the real console. We use it to check correctness, not speed.

### 9. What is FP16 vs FP32?

These are ways to store decimal numbers in a computer:

- **FP16** (half precision): uses 16 bits, accurate to about 3 decimal places. Smaller and faster, but rounds more.
- **FP32** (single precision): uses 32 bits, accurate to about 7 decimal places. Bigger but more precise.

Our kernel loads data as FP16 (saves memory) but does the math in FP32 (avoids rounding errors adding up). The final result gets converted back to FP16 for storage.

## Project file structure

```
rvv-forge/
├── include/
│   └── rvv_kernels.h         <- Describes what the kernel function looks like
├── src/
│   ├── quant_gemm.c           <- C code that sets things up and calls the kernel
│   └── kernels/
│       └── q4_gemm_inner.s    <- THE assembly kernel (the star of the show)
├── test/
│   ├── test_q4_gemm_ref.c     <- Tests the math logic (runs on any computer)
│   └── test_q4_gemm_rvv.c     <- Tests the actual assembly (needs RISC-V/QEMU)
├── bench/
│   └── bench_quant_gemm.c     <- Measures how fast the kernel runs
├── docs/
│   └── beginners-guide.md     <- You are here!
├── Dockerfile                 <- Sets up the build environment in a container
└── Makefile                   <- Build instructions ("make test" to run tests)
```

## How to build and test

```bash
# Test the math logic (works on your Mac directly):
make test-ref

# Test the actual RISC-V assembly (needs Docker running):
docker build -t rvv-forge .
docker run --rm rvv-forge make test-rvv

# Run the benchmark (via QEMU, numbers are for correctness not speed):
docker run --rm rvv-forge sh -c \
  'qemu-riscv64 -cpu rv64,v=true,vlen=256,zfh=true ./build/bench_quant_gemm 4 64 128 10'
```

## Glossary

| Term | Meaning |
|------|---------|
| **Kernel** | Not the OS kernel. Here it means a small, optimized function for one specific math operation |
| **GEMM** | GEneral Matrix Multiply. The fundamental operation |
| **Q4_0** | A specific way to compress numbers to 4 bits. The "0" means it's the simplest variant |
| **VLEN** | Vector Length. How many bits the vector unit can process at once (256 for our target) |
| **LMUL** | Length Multiplier. Groups multiple vector registers together to process more data per instruction |
| **SEW** | Selected Element Width. Whether each slot in the vector holds 8, 16, 32, or 64 bits |
| **FMA** | Fused Multiply-Add. Does `a * b + c` in one instruction instead of two |
| **Dequantize** | Convert compressed 4-bit weights back into usable floating point numbers |
| **Tail handling** | What happens when your data doesn't perfectly fill the vector. If VLEN handles 8 elements but you have 11, the last 3 are the "tail" |
| **Register** | A tiny, ultra-fast storage slot inside the CPU. Vector registers hold multiple numbers |
| **Nibble** | Half a byte (4 bits). Each byte in Q4_0 packs two nibbles |
