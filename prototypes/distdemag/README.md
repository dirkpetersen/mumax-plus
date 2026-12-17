# Distributed demag convolution prototype

`distconv.cu` computes the demag convolution h = K * m of mumax-plus with the
magnet split over MPI ranks, one GPU per rank (or several ranks on one GPU for
a functional test).

- The magnet (nx, ny, nz) is split along y in uneven blocks, so thin films
  (nz = 1) and any size work. A rank can own no rows of a magnet and no
  complex x columns, so any rank count works (`skew` tests this).
- m and h use the mumax-plus Field layout [z][y rows of this rank][x]. The
  pad and unpad kernels reorder to a private [y][z][x] FFT buffer.
- Source and destination magnets can differ in size (stray field between
  magnets): m comes in with the source row split, h goes out with the
  destination row split. The offset between the magnets is part of the kernel.
- The padded grid follows `StrayFieldKernel::kernelGrid`: m is in the first n
  cells of each axis, h is read from the last n cells.
- Forward: pad in z and x only, 2D R2C FFT over (z, x) per local y row,
  `MPI_Alltoallv` transpose to uneven slabs of the complex x axis, zero fill of
  the y padding at the receiver, 1D FFT along y. Backward: the reverse, and
  each rank gets back only its own output rows. So no rank transforms or sends
  the zero padding of the split axis.
- Every rank keeps only its slab of the transformed kernel. The real-space
  kernel is freed after its transform.

Checks:

- `ref`: rank 0 computes one 3D FFT convolution of the full grid and compares.
  Small grids only.
- `delta`: K is a shifted identity, so h at a destination cell must equal m at
  the same source cell (0 outside the source). Every rank computes the
  expected values itself and checks its own rows. Works for grids larger than one GPU.
- `corner`: the identity sits in the last kernel cell, so h is m[0] in the last
  destination cell and 0 elsewhere. This fails if the padded grid is too small.

Build and run (CUDA and MPI from the pixi environment; add `-DFP64` for double
precision, the delta error is then about 1e-15):

```bash
nvcc -O2 -std=c++17 -arch=native -I$CONDA_PREFIX/include distconv.cu -o distconv \
    -L$CONDA_PREFIX/lib -Xlinker -rpath,$CONDA_PREFIX/lib -lmpi -lcufft
mpirun --oversubscribe -np 4 ./distconv 101 30 1 ref      # nx ny nz mode [reps [dx dy dz [skew]]]
mpirun --oversubscribe -np 3 ./distconv 101 30 1 ref 2 50 40 1   # other destination
mpirun --oversubscribe -np 4 ./distconv 512 512 32 delta 3
```

`runtests.sh ./distconv` runs 19 cases (odd and size 1 grids, uneven splits,
source and destination of different size, ranks with no rows or no columns)
in all three modes, then the 10 distreal cases if a `distreal` binary is next
to the given one, and exits 1 if any run is not OK. Negative controls that were run once: an output offset that is wrong
by one row fails in ref mode; a padded grid that is one cell too small passes
ref and delta but fails in corner mode.

`kernelrows.cu` checks that a rank can compute only its own rows of the real
demag kernel: `StrayFieldKernel` on a sub-grid (same x and z extent, y origin
shifted by the first row of the rank) is bitwise equal to those rows of the
full kernel (also for a destination magnet beside the source, and with
periodic boundaries: add `pbc`). Tested in single precision. It links the
static libraries of a mumax-plus build:

```bash
B=build/temp.linux-x86_64-cpython-314/single/src
nvcc -O2 -std=c++17 -arch=native -DFP_PRECISION=SINGLE -Isrc/core -Isrc/physics \
    -Isrc/cudautil -Isrc/linsolver prototypes/distdemag/kernelrows.cu -o kernelrows \
    -Xlinker --start-group $B/physics/libphysics.a $B/core/libcore.a \
    $B/linsolver/liblinsolver.a $B/cudautil/libcudautil.a -Xlinker --end-group \
    -lcufft -lcurand
./kernelrows 32 16 8 4 20 24 4   # source, ranks, destination
```

A sub-grid shifted by one row gives FAIL (checked once).

`distreal.cu` joins both halves with the real mumax-plus code: every rank
computes its kernel rows with `StrayFieldKernel` on a sub-grid, runs the
distributed convolution of `distfft.cuh`, and compares its rows of h with the
one-GPU FFT stray field of mumax-plus (`StrayField`, `METHOD_FFT`, msat 1).
Relative error about 2e-7 in fp32 (limit 2e-6) for 10 cases (demag of 3D and thin-film
magnets, the 2D path of mumax-plus, stray field on a magnet beside the source,
pbc with a tight master grid, where the images change max |h| of the stray
field 7 times, 1 to 7 ranks). Swapping the xy and xz kernel components gives FAIL (0.45). With the double
precision libraries (`-DFP_PRECISION=DOUBLE`) all 10 cases agree to below
1e-15.
Build it like kernelrows, inside the pixi environment, with the libraries of a
CUDA 13 build and `-I$CONDA_PREFIX/include ... -lmpi -lcufft -lcurand`:

```bash
mpirun --oversubscribe -np 4 ./distreal 32 16 8             # demag
mpirun --oversubscribe -np 3 ./distreal 20 12 1 16 9 1 pbc  # stray field, pbc
```

`distfft.cuh` holds the shared parts (precision, row splits, kernels, DistFFT).

Known limits:

- The all-to-all goes through host memory. Use CUDA-aware MPI or NCCL for speed.
- MPI counts are int: the program stops above 2^30 complex values per message.

## Run on a multi-GPU node (DGX-2, SuperPOD)

These notes are for the distributed world of mumax-plus (`World(distributed=True)`),
not for the prototypes above.

GPU per rank. Start one MPI rank per GPU. mumax-plus gives each rank the GPU
with the number (rank on its node) modulo (number of visible GPUs). So
`mpirun -np 16` on a DGX-2 puts one rank on each of the 16 GPUs. If you set
`CUDA_VISIBLE_DEVICES` to one GPU per rank, each rank uses that GPU. Create
the distributed `World` before any other mumax-plus object, because the GPU is
selected when that `World` is made. If mumax-plus already uses another GPU,
the run stops with an error.

CUDA-aware MPI. The halo exchange and the demag all-to-all can send GPU
memory directly (over NVLink and NVSwitch) instead of copying it through the
host. mumax-plus uses this path if Open MPI reports CUDA support at run time
(`MPIX_Query_cuda_support`). You can set it with `MUMAXPLUS_CUDA_AWARE=1` (on)
or `MUMAXPLUS_CUDA_AWARE=0` (off). Set it for MPICH, Cray MPICH or MVAPICH2,
because mumax-plus does not ask those libraries. Set it to 1 only if the MPI
library really accepts GPU pointers, else the run stops with a segmentation
fault. Other values than 0 and 1 stop the run. The benchmark below prints
`cuda_aware` for each rank. Both paths give bitwise the same results. To test
the GPU path, run (the test skips if MPI is not CUDA-aware):

```bash
OMPI_MCA_pml=ucx MUMAXPLUS_CUDA_AWARE=1 pytest test/test_distributed.py -k cuda_aware
```

- Open MPI: `ompi_info --parsable --all | grep mpi_built_with_cuda_support`
  must show `value:true`. On NVIDIA systems use a current HPC-X (Open MPI with
  UCX); old UCX versions have bugs with GPU memory. Use `--mca pml ucx` so that
  UCX moves the GPU buffers.
- HPC-X: HCOLL does the all-to-all on GPU buffers only with
  `-x HCOLL_GPU_ENABLE=1`; else turn it off with `--mca coll_hcoll_enable 0`.
- CPU binding: bind each rank near its GPU. Check with `--report-bindings`, or
  give each rank one GPU with `CUDA_VISIBLE_DEVICES` in a wrapper script and bind
  to the matching NUMA node.
- More ranks than GPUs: the ranks share the GPUs (rank modulo GPU count). This
  works, but it is slower than one rank per GPU.
- In the conda-forge Open MPI 5.0.11 of our pixi environment the `cuda`
  accelerator component does not start (with driver 595), so the run time check
  says "not CUDA-aware". With `MUMAXPLUS_CUDA_AWARE=1 mpirun --mca pml ucx`
  the device path works and gives bitwise the same results as the host path.

Benchmark. `test/mpi/bench_distributed.py` runs exchange, demag, uniaxial
anisotropy and a bias field with a fixed time step, and prints the time per
step, split into halo exchange, demag (FFT, kernel product
and all-to-all), the all-to-all alone, and the rest. The timers wait for the GPU,
so they make the run a little slower. Each column is the maximum over the
ranks. Strong scaling keeps the grid; weak scaling multiplies ny by the number of
ranks. A failed run (for example out of memory) is shown as FAILED, and the
driver goes on with the next process count.

```bash
B=test/mpi/bench_distributed.py
python $B --scaling strong --np 8,16 --grid 4096,4096,16 --steps 20 \
    --mpirun "mpirun --mca pml ucx --bind-to numa"
python $B --scaling strong --np 1,2,4,8,16 --grid 2048,2048,16 --steps 20 \
    --mpirun "mpirun --mca pml ucx --bind-to numa"
python $B --scaling weak --np 1,2,4,8,16 --grid 4096,256,16 --steps 20 \
    --mpirun "mpirun --mca pml ucx --bind-to numa"
python $B --np 4 --grid 1024,1024,16 --verbose   # times of every rank
```

The driver adds `-np N` to the launcher. Under Slurm, start each run by hand
(`srun -n 8 --gpus-per-task 1 python $B --run --grid 4096,4096,16`) and read the
`BENCH` lines.

Memory: for 4096x4096x16 in single precision the demag alone needs about
95 to 120 GB divided by the number of ranks (kernel 51.5 GB, m in Fourier
space 25.8 GB, all-to-all buffer 8.6 GB, two FFT buffers of 4.3 GB each). On 32 GB V100 GPUs (DGX-2) start strong
scaling at np 8, or use 2048x2048x16 for fewer ranks.
