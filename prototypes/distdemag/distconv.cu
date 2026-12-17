// Prototype: the demag convolution h = K * m on a padded grid, split over
// MPI ranks in z slabs (one GPU per rank, or several ranks on one GPU).
//
// Forward:  2D R2C FFT (x, y) per z plane -> all-to-all transpose to y slabs
//           -> 1D FFT along z.
// Multiply: h_i = sum_j K_ij m_j in Fourier space (K symmetric, 6 components).
// Backward: the same steps in reverse order.
//
// Rank 0 checks the result against one 3D FFT convolution of the full grid.
//
// shortcut: all-to-all goes through host memory, so any MPI works; use
// CUDA-aware MPI or NCCL when the speed over many GPUs matters.

#include <cufft.h>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) check((x) == 0, #x, __LINE__)
static void check(bool ok, const char* what, int line) {
  if (!ok) {
    std::fprintf(stderr, "error at line %d: %s\n", line, what);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// Same values on every rank, so no rank must send its input to rank 0.
__host__ __device__ float testValue(long idx, int comp, int seed) {
  unsigned h = static_cast<unsigned>(idx) * 2654435761u + comp * 97u + seed * 7919u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return (h & 0xffff) / 32768.0f - 1.0f;
}

// Fill comps [ncomp][nzl][ny][nx] for the global z planes z0 .. z0+nzl-1.
__global__ void k_fill(float* out, int ncomp, long nPerComp, long offset, int seed) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= nPerComp)
    return;
  for (int c = 0; c < ncomp; c++)
    out[c * nPerComp + i] = testValue(offset + i, c, seed);
}

// K order: xx, yy, zz, xy, xz, yz.
__global__ void k_apply(cufftComplex* h, const cufftComplex* m, const cufftComplex* k,
                        long n, float scale) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  const int sym[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
  for (int a = 0; a < 3; a++) {
    cufftComplex s = {0, 0};
    for (int b = 0; b < 3; b++) {
      cufftComplex kk = k[sym[a][b] * n + i], mm = m[b * n + i];
      s.x += kk.x * mm.x - kk.y * mm.y;
      s.y += kk.x * mm.y + kk.y * mm.x;
    }
    h[a * n + i] = {s.x * scale, s.y * scale};
  }
}

static int blocks(long n) { return static_cast<int>((n + 255) / 256); }

struct DistFFT {
  int nx, ny, nz, nxc, nzl, nyl, P, rank;
  long slab, pencil;  // complex elements per comp: z slab and y slab
  cufftHandle plan2dF, plan2dB, planZ;
  cufftComplex* packed;
  std::vector<cufftComplex> hostSend, hostRecv;

  DistFFT(int nx_, int ny_, int nz_, int P_, int rank_)
      : nx(nx_), ny(ny_), nz(nz_), P(P_), rank(rank_) {
    nxc = nx / 2 + 1;
    nzl = nz / P;
    nyl = ny / P;
    slab = static_cast<long>(nzl) * ny * nxc;
    pencil = static_cast<long>(nz) * nyl * nxc;  // equal to slab
    int n2[2] = {ny, nx};
    CK(cufftPlanMany(&plan2dF, 2, n2, nullptr, 1, ny * nx, nullptr, 1, ny * nxc,
                     CUFFT_R2C, nzl));
    CK(cufftPlanMany(&plan2dB, 2, n2, nullptr, 1, ny * nxc, nullptr, 1, ny * nx,
                     CUFFT_C2R, nzl));
    int n1[1] = {nz};
    int stride = nyl * nxc;
    CK(cufftPlanMany(&planZ, 1, n1, n1, stride, 1, n1, stride, 1, CUFFT_C2C, stride));
    CK(cudaMalloc(&packed, slab * sizeof(cufftComplex)));
    hostSend.resize(slab);
    hostRecv.resize(slab);
  }

  // Exchange equal blocks of `count` complex values with all ranks.
  void alltoall(cufftComplex* buf) {
    long count = slab / P;
    CK(cudaMemcpy(hostSend.data(), buf, slab * sizeof(cufftComplex),
                  cudaMemcpyDeviceToHost));
    CK(MPI_Alltoall(hostSend.data(), 2 * count, MPI_FLOAT, hostRecv.data(), 2 * count,
                    MPI_FLOAT, MPI_COMM_WORLD));
    CK(cudaMemcpy(buf, hostRecv.data(), slab * sizeof(cufftComplex),
                  cudaMemcpyHostToDevice));
  }

  // real [nzl][ny][nx] -> complex [nz][nyl][nxc] (one component).
  void forward(float* in, cufftComplex* out) {
    CK(cufftExecR2C(plan2dF, in, packed));
    // [zl][y][xc] -> blocks per destination rank s: [zl][y in slab s][xc]
    size_t row = sizeof(cufftComplex) * nyl * nxc;
    for (int s = 0; s < P; s++)
      CK(cudaMemcpy2D(out + s * slab / P, row, packed + static_cast<long>(s) * nyl * nxc,
                      sizeof(cufftComplex) * ny * nxc, row, nzl,
                      cudaMemcpyDeviceToDevice));
    alltoall(out);  // now [z][yl][xc]: block q holds z planes of rank q
    CK(cufftExecC2C(planZ, out, out, CUFFT_FORWARD));
  }

  // complex [nz][nyl][nxc] -> real [nzl][ny][nx] (one component, unscaled).
  void backward(cufftComplex* in, float* out) {
    CK(cufftExecC2C(planZ, in, in, CUFFT_INVERSE));
    alltoall(in);  // now block s holds [zl][y in slab s][xc]
    size_t row = sizeof(cufftComplex) * nyl * nxc;
    for (int s = 0; s < P; s++)
      CK(cudaMemcpy2D(packed + static_cast<long>(s) * nyl * nxc,
                      sizeof(cufftComplex) * ny * nxc, in + s * slab / P, row, row, nzl,
                      cudaMemcpyDeviceToDevice));
    CK(cufftExecC2R(plan2dB, packed, out));
  }
};

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int P, rank;
  MPI_Comm_size(MPI_COMM_WORLD, &P);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  CK(cudaSetDevice(rank % ndev));

  int nx = argc > 1 ? std::atoi(argv[1]) : 64;
  int ny = argc > 2 ? std::atoi(argv[2]) : 32;
  int nz = argc > 3 ? std::atoi(argv[3]) : 16;
  if (ny % P || nz % P || nx % 2) {
    if (rank == 0)
      std::fprintf(stderr, "ny and nz must be multiples of the rank count, nx even\n");
    MPI_Finalize();
    return 1;
  }

  DistFFT f(nx, ny, nz, P, rank);
  long nReal = static_cast<long>(f.nzl) * ny * nx;  // real values per comp, local
  long offset = rank * nReal;                         // global index of first cell
  float *m, *k, *h;
  cufftComplex *mf, *kf, *hf;
  CK(cudaMalloc(&m, 3 * nReal * sizeof(float)));
  CK(cudaMalloc(&k, 6 * nReal * sizeof(float)));
  CK(cudaMalloc(&h, 3 * nReal * sizeof(float)));
  CK(cudaMalloc(&mf, 3 * f.slab * sizeof(cufftComplex)));
  CK(cudaMalloc(&kf, 6 * f.slab * sizeof(cufftComplex)));
  CK(cudaMalloc(&hf, 3 * f.slab * sizeof(cufftComplex)));
  k_fill<<<blocks(nReal), 256>>>(m, 3, nReal, offset, 1);
  k_fill<<<blocks(nReal), 256>>>(k, 6, nReal, offset, 2);

  for (int c = 0; c < 6; c++)
    f.forward(k + c * nReal, kf + c * f.slab);

  float scale = 1.0f / (static_cast<float>(nx) * ny * nz);
  int reps = argc > 4 ? std::atoi(argv[4]) : 10;
  double t = 0;
  for (int r = 0; r <= reps; r++) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int c = 0; c < 3; c++)
      f.forward(m + c * nReal, mf + c * f.slab);
    k_apply<<<blocks(f.slab), 256>>>(hf, mf, kf, f.slab, scale);
    for (int c = 0; c < 3; c++)
      f.backward(hf + c * f.slab, h + c * nReal);
    CK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    if (r > 0)  // first run is the warm-up
      t += MPI_Wtime() - t0;
  }

  // Gather h on rank 0, component by component.
  long nAll = static_cast<long>(nx) * ny * nz;
  std::vector<float> hLocal(3 * nReal), hAll(rank == 0 ? 3 * nAll : 0);
  CK(cudaMemcpy(hLocal.data(), h, 3 * nReal * sizeof(float), cudaMemcpyDeviceToHost));
  for (int c = 0; c < 3; c++)
    CK(MPI_Gather(hLocal.data() + c * nReal, nReal, MPI_FLOAT,
                  rank == 0 ? hAll.data() + c * nAll : nullptr, nReal, MPI_FLOAT, 0,
                  MPI_COMM_WORLD));

  if (rank == 0) {
    // Reference: one 3D FFT convolution of the full grid.
    long nc = static_cast<long>(nz) * ny * (nx / 2 + 1);
    float *M, *K, *H;
    cufftComplex *MF, *KF, *HF;
    CK(cudaMalloc(&M, 3 * nAll * sizeof(float)));
    CK(cudaMalloc(&K, 6 * nAll * sizeof(float)));
    CK(cudaMalloc(&H, 3 * nAll * sizeof(float)));
    CK(cudaMalloc(&MF, 3 * nc * sizeof(cufftComplex)));
    CK(cudaMalloc(&KF, 6 * nc * sizeof(cufftComplex)));
    CK(cudaMalloc(&HF, 3 * nc * sizeof(cufftComplex)));
    k_fill<<<blocks(nAll), 256>>>(M, 3, nAll, 0, 1);
    k_fill<<<blocks(nAll), 256>>>(K, 6, nAll, 0, 2);
    cufftHandle pf, pb;
    CK(cufftPlan3d(&pf, nz, ny, nx, CUFFT_R2C));
    CK(cufftPlan3d(&pb, nz, ny, nx, CUFFT_C2R));
    for (int c = 0; c < 6; c++)
      CK(cufftExecR2C(pf, K + c * nAll, KF + c * nc));
    for (int c = 0; c < 3; c++)
      CK(cufftExecR2C(pf, M + c * nAll, MF + c * nc));
    k_apply<<<blocks(nc), 256>>>(HF, MF, KF, nc, scale);
    for (int c = 0; c < 3; c++)
      CK(cufftExecC2R(pb, HF + c * nc, H + c * nAll));
    std::vector<float> ref(3 * nAll);
    CK(cudaMemcpy(ref.data(), H, 3 * nAll * sizeof(float), cudaMemcpyDeviceToHost));
    double maxDiff = 0, maxRef = 0;
    for (long i = 0; i < 3 * nAll; i++) {
      maxDiff = std::fmax(maxDiff, std::fabs(hAll[i] - ref[i]));
      maxRef = std::fmax(maxRef, std::fabs(ref[i]));
    }
    double rel = maxDiff / maxRef;
    std::printf("grid %dx%dx%d, %d ranks, %d GPUs: %.3f ms per convolution, "
                "max error / max |h| = %.2e %s\n",
                nx, ny, nz, P, ndev, 1e3 * t / reps, rel, rel < 1e-5 ? "OK" : "FAIL");
    if (rel >= 1e-5)
      MPI_Abort(MPI_COMM_WORLD, 2);
  }
  MPI_Finalize();
  return 0;
}
