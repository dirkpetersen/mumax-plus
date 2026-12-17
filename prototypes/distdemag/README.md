# Distributed demag convolution prototype

`distconv.cu` computes the demag convolution h = K * m on a padded grid that is
split in z slabs over MPI ranks, and checks it against one 3D FFT
convolution of the full grid on rank 0.

Steps: 2D R2C FFT per z plane, all-to-all transpose to y slabs, 1D FFT along z,
multiply with the kernel (6 components), and the same steps back.

Build and run (CUDA and MPI from the pixi environment):

```bash
nvcc -O2 -std=c++17 -arch=native -I$CONDA_PREFIX/include distconv.cu -o distconv \
    -L$CONDA_PREFIX/lib -Xlinker -rpath,$CONDA_PREFIX/lib -lmpi -lcufft
mpirun --oversubscribe -np 4 ./distconv 512 512 64 5   # nx ny nz repetitions
```

ny and nz must be multiples of the rank count. Rank r uses GPU r % (GPU count),
so several ranks can share one GPU for a functional test.

Known limits:
- The all-to-all goes through host memory. Use CUDA-aware MPI or NCCL for speed.
- Every rank keeps the transformed kernel of its own y slab only, so the memory
  per rank falls as 1/ranks, but the zero padding is still transformed.
