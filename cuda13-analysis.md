# CUDA 13 features for mumax-plus

Status on 2026-12-16, for `mumax/plus` master at `20d8980`. The newest CUDA release is 13.5 (November 2026). This analysis did not build or run mumax-plus with CUDA 13. All statements about the code are from reading it.

## 1. What mumax-plus uses today

| Area | Current code |
|---|---|
| Toolkit | Release wheels are built with CUDA 12.4.1 (`.github/workflows`). `CMAKE_CUDA_STANDARD 14`, `CMAKE_CUDA_ARCHITECTURES native` (`CMakeLists.txt`). |
| Kernel launch | `cudaLaunch` calls `cudaDeviceSynchronize()` after every kernel (`src/cudautil/cudalaunch.hpp:17`). There are 74 call sites. |
| Streams | One global stream (`src/cudautil/cudastream.cu`). |
| Memory | Own pool `GpuMemoryPool` keyed by exact block size, on top of `cudaMalloc` (`src/cudautil/gpumemorypool.cu`). Each field component is one buffer. |
| Reductions | `cudaLaunchReductionKernel` starts one block of 256 threads for the whole grid (`cudalaunch.hpp:24`, `src/core/reduce.cu`). |
| Demag FFT | `cufftPlan3d`, then one `cufftExec` per component (3 forward, 3 backward), with separate pad, multiply and unpad kernels (`src/physics/strayfieldfft.cu:179-250`). |
| CUDA Graphs, CUB/Thrust, `cudaMallocAsync` | Not used. |

## 2. Changes that CUDA 13 makes necessary

1. **Vera Rubin (HCIC) needs CUDA 13.** A wheel built with CUDA 12.4 has no code for Blackwell or Rubin GPUs. Build HCIC binaries with CUDA 13.x and with an explicit architecture list. `native` only works when the build machine has the target GPU.
2. **CUDA 13.0 removed offline compilation for older GPUs** (the Features Archive lists the removed architectures; to our knowledge these are Maxwell, Pascal and Volta, compute capability below 7.5). The README promises support from compute capability 5.2. Keep a CUDA 12.x wheel for old GPUs, or raise the minimum.
3. **CCCL 3 (CUB and Thrust in CUDA 13) needs C++17.** Set `CMAKE_CUDA_STANDARD 17` before using CUB (see 3.4).
4. **Legacy cuFFT callbacks are deprecated** in CUDA 13. Use LTO callbacks (available from CUDA 12.6 Update 2) if callbacks are added (see 3.3).
5. **CUDA 13.2 removed the multi-device launch APIs.** Multi-GPU work must not use them. Use NCCL, NVSHMEM or CUDA-aware MPI instead.

## 3. Features that give an advantage, ranked

### 3.1 Stream-ordered memory pool (`cudaMallocAsync`, `cudaMemPool_t`). High value, small change.

Replace `GpuMemoryPool` with the CUDA stream-ordered allocator. CUDA then reuses memory safely across streams, and the pool can be trimmed or queried (CUDA 13.2 added queries for pool properties). This is the base for 3.2 and for multi-GPU work. The feature is older than CUDA 13, but it is the first step.

It also removes a bug that matters for large grids: `GpuMemoryPool::recycle` stores the block size in an `int` (`gpumemorypool.cu`, `int size = inUseIt->second;`). Blocks of 2 GiB or more get a wrong size key. They are not reused, and each new request calls `cudaMalloc` again until the GPU is out of memory. One component of a 4096 x 4096 x 16 field in double precision is exactly 2 GiB. The padded demag buffer for this grid is larger than 2 GiB per component in single precision too. `printInfo` has the same problem.

### 3.2 Remove the per-kernel sync and use CUDA Graphs. High value, medium change.

`cudaDeviceSynchronize()` after each of the 74 launch sites stops the CPU and the GPU from overlapping. For small and medium grids, launch and sync time is a large part of each step. Steps:

1. Remove the sync from `cudaLaunch`. Add `cudaStreamSynchronize` only where data goes back to the host (reductions, `getData`, Python access).
2. Capture one Runge-Kutta stage (or one full step) into a CUDA Graph and replay it. Graph capture of cuFFT works, and LTO callbacks can be captured (legacy callbacks cannot).

Expected gain: large for small grids, small for very large grids, where memory bandwidth is the limit.

### 3.3 Faster demag FFT. High value for large grids, medium change.

The demag field is memory-bound. Options:

- One batched plan (`cufftPlanMany` with batch 3) in place of three separate transforms.
- cuFFT LTO callbacks: do the padding and the multiplication by `Msat` in the load callback of the forward FFT, and the unpadding in the store callback of the inverse FFT. This removes the `k_pad` and `k_unpad` passes and the full-size padded buffer reads and writes.
- Later, cuFFTMp for multi-GPU (its release notes list CUDA 13 support and LTO support).

### 3.4 CUB reductions (CCCL 3). Medium value, small change.

The reductions (max torque for the adaptive time step, averages, max norms) run on one block of 256 threads. On a large grid one block uses a small part of the GPU. `cub::DeviceReduce` uses the whole GPU and is maintained by NVIDIA. This needs C++17 (see 2.3).

### 3.5 Green contexts (runtime API). Low value now.

Green contexts split the SMs of one GPU into parts. This can help to run several small simulations at the same time on a large GPU (parameter sweeps), or to give the stray field calculation its own SMs. Use them only after 3.2 is done.

### 3.6 Process checkpointing. Low effort, useful for long runs.

CUDA 13.3 coverage lists process checkpointing. This could let a hero run that takes days stop and continue on a batch system. Check the support on the HCIC software stack before planning on it. mumax-plus can also save and load the state as OVF files.

## 4. Features with no clear advantage

- **CUDA Tile, cuTile Python and Tile C++ (13.1 to 13.3).** These target tensor-core work like matrix products and attention. The stencil and element-wise kernels of mumax-plus are memory-bound and do not use tensor cores.
- **Low-precision formats (FP8, MXFP8).** Micromagnetics needs FP32 or FP64.
- **CompileIQ autotuning (13.3).** Gains are reported for GEMM and attention kernels. A small gain on stencils is possible but not shown.

## 5. Suggested order

1. Fix the `int` size in `GpuMemoryPool`, or replace it with `cudaMallocAsync` (3.1).
2. Build with CUDA 13 for Blackwell and Rubin, with an explicit architecture list and C++17 (section 2).
3. CUB reductions (3.4).
4. Remove the per-kernel sync, then add CUDA Graphs (3.2).
5. Batched FFT and LTO callbacks (3.3).
6. Multi-GPU (cuFFTMp, halo exchange) on top of 1 to 5.

Steps 1 to 5 also make one GPU faster. They do not depend on the multi-GPU project.

## 6. Also check

- `Grid::ncells()` (`src/core/grid.hpp:51`), `cudaLaunch(int N, ...)` and the kernel indices are `int`. The padded demag grid for 4096 x 4096 x 16 is 8192 x 8192 x 32 = 2^31 cells (`StrayFieldKernel::kernelGrid`), which is one more than the largest `int`. This size overflows today. Change the cell counts and indices to 64 bits before very large runs.

## Sources

- [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)
- [CUDA Features Archive](https://docs.nvidia.com/cuda/cuda-features-archive/index.html)
- [CUDA 13.3 Features Archive (PDF)](https://docs.nvidia.com/cuda/archive/13.3.0/pdf/CUDA_Features_Archive.pdf)
- [cuFFT deprecated functionality](https://docs.nvidia.com/cuda/cufft/deprecated-functionality.html)
- [cuFFTMp release notes](https://docs.nvidia.com/hpc-sdk/cufftmp/release_notes.html)
- [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive)
