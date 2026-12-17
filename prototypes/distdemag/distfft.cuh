// Shared parts of the distributed demag convolution prototype: precision,
// error check, row splits, pad/unpad/apply kernels and the DistFFT class.
// Used by distconv.cu (synthetic checks) and distreal.cu (real mumax-plus
// kernel). See distconv.cu for the method.
#pragma once

#include <cufft.h>
#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Precision as in mumax-plus: one build per precision (-DFP64 for double).
#ifdef FP64
typedef double real;
typedef cufftDoubleComplex complex;
const cufftType R2C = CUFFT_D2Z, C2R = CUFFT_Z2D, C2C = CUFFT_Z2Z;
const auto execR2C = cufftExecD2Z;
const auto execC2R = cufftExecZ2D;
const auto execC2C = cufftExecZ2Z;
#define MPI_REAL_T MPI_DOUBLE
const double tolerance = 1e-12;
#else
typedef float real;
typedef cufftComplex complex;
const cufftType R2C = CUFFT_R2C, C2R = CUFFT_C2R, C2C = CUFFT_C2C;
const auto execR2C = cufftExecR2C;
const auto execC2R = cufftExecC2R;
const auto execC2C = cufftExecC2C;
#define MPI_REAL_T MPI_FLOAT
const double tolerance = 1e-5;
#endif

#define CK(x) check(static_cast<long>(x), #x, __LINE__)
static void check(long code, const char* what, int line) {
  if (code != 0) {
    std::fprintf(stderr, "error %ld at line %d: %s\n", code, line, what);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// At least one block: a rank can own 0 cells, and the kernels check the bound.
static int blocks(long n) { return std::max(1, static_cast<int>((n + 255) / 256)); }

// Padded size as in StrayFieldKernel::kernelGrid: src + dst - 1, made even if > 5.
static int paddedSize(int ns, int nd) {
  int p = ns + nd - 1;
  return (p > 5 && p % 2 == 1) ? p + 1 : p;
}

// Rows per rank: even, or "skew" (no rows on rank `empty`), so that the code
// also runs with ranks that own no rows of a magnet, as with a real Field
// decomposition by world position.
static std::vector<int> rowSplit(int n, int P, bool skew, int empty) {
  std::vector<int> count(P, 0);
  int users = skew && P > 1 ? P - 1 : P;
  for (int i = 0, r = 0; r < P; r++) {
    if (users < P && r == empty)
      continue;
    count[r] = n / users + (i < n % users ? 1 : 0);
    i++;
  }
  return count;
}

// Uneven split of n items over P ranks: start and count of rank r.
static int splitStart(int n, int P, int r) { return r * (n / P) + std::min(r, n % P); }
static int splitCount(int n, int P, int r) { return n / P + (r < n % P ? 1 : 0); }

// Same values on every rank, so no rank must send its input to rank 0.
__host__ __device__ real testValue(long idx, int comp, int seed) {
  unsigned h = static_cast<unsigned>(idx) * 2654435761u + comp * 97u + seed * 7919u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return (h & 0xffff) / real(32768) - 1;
}

// m[c][z][yl][x] (the mumax-plus Field layout) for global rows y0 .. y0+nyl-1
// of a magnet with ny rows. The value depends on the global cell only.
__global__ void k_fillM(real* m, long nPerComp, int nyl, int nx, int y0, int ny) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= nPerComp)
    return;
  int x = i % nx;
  int yl = (i / nx) % nyl;
  long z = i / (static_cast<long>(nx) * nyl);
  long g = (z * ny + y0 + yl) * nx + x;
  for (int c = 0; c < 3; c++)
    m[c * nPerComp + i] = testValue(g, c, 1);
}

// Real-space kernel K[c][yl][z][x] on the padded grid, rows y0 ...
// delta: identity shifted by (oy, oz, ox), so that h at the output equals m.
__global__ void k_fillK(real* k, long nPerComp, long offset, bool delta, int pz, int px,
                        int oy, int oz, int ox) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= nPerComp)
    return;
  long g = offset + i;
  bool atShift = g == (static_cast<long>(oy) * pz + oz) * px + ox;
  for (int c = 0; c < 6; c++)
    k[c * nPerComp + i] = delta ? (c < 3 && atShift ? 1 : 0) : testValue(g, c, 2);
}

// in [nz][nyl][nx] (Field layout) -> out [nyl][pz][px], zero padded in z and x.
// The private FFT buffer has y outermost, so each y row is one 2D (z, x) FFT.
__global__ void k_pad(real* out, const real* in, long n, int nyl, int nz, int nx, int pz,
                      int px) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  int x = i % px;
  int z = (i / px) % pz;
  long y = i / (static_cast<long>(px) * pz);
  out[i] = (z < nz && x < nx) ? in[(static_cast<long>(z) * nyl + y) * nx + x] : real(0);
}

// in [nyl][pz][px] -> out [nz][nyl][nx] (Field layout), from the last cells, scaled.
__global__ void k_unpad(real* out, const real* in, long n, int nyl, int nz, int nx, int pz,
                        int px, real scale) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  int x = i % nx;
  long y = (i / nx) % nyl;
  int z = i / (static_cast<long>(nx) * nyl);
  out[i] = scale * in[(y * pz + (pz - nz + z)) * px + (px - nx + x)];
}

// K order: xx, yy, zz, xy, xz, yz.
__global__ void k_apply(complex* h, const complex* m, const complex* k,
                        long n) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  const int sym[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
  complex mm[3] = {m[i], m[n + i], m[2 * n + i]};  // read all first: h may be m
  for (int a = 0; a < 3; a++) {
    complex s = {0, 0};
    for (int b = 0; b < 3; b++) {
      complex kk = k[sym[a][b] * n + i];
      s.x += kk.x * mm[b].x - kk.y * mm[b].y;
      s.y += kk.x * mm[b].y + kk.y * mm[b].x;
    }
    h[a * n + i] = s;
  }
}

// The same product written out, as in k_apply_kernel_3d of mumax-plus, so the
// reference does not share the index table of k_apply.
__global__ void k_applyRef(complex* h, const complex* m, const complex* k, long n) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  complex mx = m[i], my = m[n + i], mz = m[2 * n + i];
  complex kxx = k[i], kyy = k[n + i], kzz = k[2 * n + i];
  complex kxy = k[3 * n + i], kxz = k[4 * n + i], kyz = k[5 * n + i];
  auto mul = [](complex a, complex b) {
    return complex{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
  };
  auto add3 = [](complex a, complex b, complex c) {
    return complex{a.x + b.x + c.x, a.y + b.y + c.y};
  };
  h[i] = add3(mul(kxx, mx), mul(kxy, my), mul(kxz, mz));
  h[n + i] = add3(mul(kxy, mx), mul(kyy, my), mul(kyz, mz));
  h[2 * n + i] = add3(mul(kxz, mx), mul(kyz, my), mul(kzz, mz));
}

struct Comm {
  int P, rank;
};

// Plans and buffers for one input row split (source magnet rows or kernel
// rows) and one output row split (destination magnet rows).
struct DistFFT {
  Comm cm;
  int py, pz, px, pxc;
  std::vector<int> rowStart, rowCount;  // input rows per rank
  std::vector<int> outStart, outCount;  // output rows per rank
  std::vector<int> xcStart, xcCount;    // complex x columns per rank
  int nyl, nylOut, nxs;                 // own input rows, output rows, columns
  long stage1;                          // complex values in [max rows][pz][pxc]
  long slab;                            // complex values in [py][pz][nxs]
  cufftHandle plan1F = 0, plan1B = 0, planY = 0;
  complex* c1;
  std::vector<complex> hostSend, hostRecv;

  // inRows, outRows: rows per rank (a rank can have 0); the complex x
  // columns are split evenly, so ranks past px/2+1 have 0 columns.
  DistFFT(Comm cm_, std::vector<int> inRows, std::vector<int> outRows, int py_, int pz_,
          int px_)
      : cm(cm_), py(py_), pz(pz_), px(px_), pxc(px_ / 2 + 1), rowCount(inRows),
        outCount(outRows) {
    for (int r = 0, a = 0, b = 0; r < cm.P; a += rowCount[r], b += outCount[r], r++) {
      rowStart.push_back(a);
      outStart.push_back(b);
      xcStart.push_back(splitStart(pxc, cm.P, r));
      xcCount.push_back(splitCount(pxc, cm.P, r));
    }
    nyl = rowCount[cm.rank];
    nylOut = outCount[cm.rank];
    nxs = xcCount[cm.rank];
    stage1 = static_cast<long>(std::max(nyl, nylOut)) * pz * pxc;
    slab = static_cast<long>(py) * pz * nxs;
    // no plans for a batch of 0: cuFFT rejects it
    if (pz > 1) {
      int n2[2] = {pz, px};
      if (nyl > 0)
        CK(cufftPlanMany(&plan1F, 2, n2, nullptr, 1, pz * px, nullptr, 1, pz * pxc,
                         R2C, nyl));
      if (nylOut > 0)  // the kernel transform needs no backward plan
        CK(cufftPlanMany(&plan1B, 2, n2, nullptr, 1, pz * pxc, nullptr, 1, pz * px,
                         C2R, nylOut));
    } else {
      int n1[1] = {px};
      if (nyl > 0)
        CK(cufftPlanMany(&plan1F, 1, n1, nullptr, 1, px, nullptr, 1, pxc, R2C, nyl));
      if (nylOut > 0)
        CK(cufftPlanMany(&plan1B, 1, n1, nullptr, 1, pxc, nullptr, 1, px, C2R, nylOut));
    }
    if (hasPlanY()) {
      int n1[1] = {py};
      int stride = pz * nxs;
      CK(cufftPlanMany(&planY, 1, n1, n1, stride, 1, n1, stride, 1, C2C, stride));
    }
    CK(cudaMalloc(&c1, stage1 * sizeof(complex)));
    long maxBuf = std::max(stage1, slab);
    hostSend.resize(maxBuf);
    hostRecv.resize(maxBuf);
  }

  // a length 1 FFT is the identity, and a rank with no columns has no work
  bool hasPlanY() const { return py > 1 && nxs > 0; }

  ~DistFFT() {
    // the same conditions as at creation: a plan handle of 0 can be valid
    if (nyl > 0)
      cufftDestroy(plan1F);
    if (nylOut > 0)
      cufftDestroy(plan1B);
    if (hasPlanY())
      cufftDestroy(planY);
    cudaFree(c1);
  }

  // All-to-all of complex values with counts and displacements per rank.
  void alltoallv(const complex* dSend, long nSend, const std::vector<long>& sc,
                 const std::vector<long>& sd, complex* dRecv, long nRecv,
                 const std::vector<long>& rc, const std::vector<long>& rd) {
    std::vector<int> isc, isd, irc, ird;
    for (int r = 0; r < cm.P; r++) {
      for (long v : {sc[r], sd[r], rc[r], rd[r]})
        if (2 * v > INT_MAX)
          CK(1);  // shortcut: int MPI counts, use MPI_Alltoallv_c beyond 2^30 values
      isc.push_back(2 * sc[r]);
      isd.push_back(2 * sd[r]);
      irc.push_back(2 * rc[r]);
      ird.push_back(2 * rd[r]);
    }
    // no zero-size copies: a rank can have nothing to send or receive
    if (nSend > 0)
      CK(cudaMemcpy(hostSend.data(), dSend, nSend * sizeof(complex),
                    cudaMemcpyDeviceToHost));
    CK(MPI_Alltoallv(hostSend.data(), isc.data(), isd.data(), MPI_REAL_T,
                     hostRecv.data(), irc.data(), ird.data(), MPI_REAL_T,
                     MPI_COMM_WORLD));
    if (nRecv > 0)
      CK(cudaMemcpy(dRecv, hostRecv.data(), nRecv * sizeof(complex),
                    cudaMemcpyHostToDevice));
  }

  // real [nyl][pz][px] (padded in z and x) -> complex [py][pz][nxs].
  void forward(real* in, complex* out, complex* packed) {
    if (nyl > 0)
      CK(execR2C(plan1F, in, c1));
    // block for rank s: [nyl][pz][xc of s]
    std::vector<long> sc(cm.P), sd(cm.P), rc(cm.P), rd(cm.P);
    long pos = 0;  // in packed
    for (int s = 0; s < cm.P; s++) {
      sc[s] = static_cast<long>(nyl) * pz * xcCount[s];
      sd[s] = pos;
      if (sc[s] > 0)
        CK(cudaMemcpy2D(packed + pos, xcCount[s] * sizeof(complex), c1 + xcStart[s],
                        pxc * sizeof(complex), xcCount[s] * sizeof(complex),
                        static_cast<size_t>(nyl) * pz, cudaMemcpyDeviceToDevice));
      pos += sc[s];
    }
    // from rank q: [rows of q][pz][nxs], in row order -> first rows of out
    long rpos = 0;
    for (int q = 0; q < cm.P; q++) {
      rc[q] = static_cast<long>(rowCount[q]) * pz * nxs;
      rd[q] = rpos;
      rpos += rc[q];
    }
    alltoallv(packed, pos, sc, sd, out, rpos, rc, rd);
    if (slab > rpos)  // y padding
      CK(cudaMemset(out + rpos, 0, (slab - rpos) * sizeof(complex)));
    if (hasPlanY())
      CK(execC2C(planY, out, out, CUFFT_FORWARD));
  }

  // complex [py][pz][nxs] -> real [nylOut][pz][px], unscaled. `in` is overwritten.
  // Rank q gets rows oy + outStart[q] ... of the result.
  void backward(complex* in, real* out, complex* packed, int oy) {
    if (hasPlanY())
      CK(execC2C(planY, in, in, CUFFT_INVERSE));
    std::vector<long> sc(cm.P), sd(cm.P), rc(cm.P), rd(cm.P);
    long rpos = 0;
    for (int q = 0; q < cm.P; q++) {
      sc[q] = static_cast<long>(outCount[q]) * pz * nxs;
      sd[q] = static_cast<long>(oy + outStart[q]) * pz * nxs;
    }
    for (int s = 0; s < cm.P; s++) {
      rc[s] = static_cast<long>(nylOut) * pz * xcCount[s];
      rd[s] = rpos;
      rpos += rc[s];
    }
    alltoallv(in, slab, sc, sd, packed, rpos, rc, rd);
    for (int s = 0; s < cm.P; s++)
      if (rc[s] > 0)
        CK(cudaMemcpy2D(c1 + xcStart[s], pxc * sizeof(complex), packed + rd[s],
                        xcCount[s] * sizeof(complex),
                        xcCount[s] * sizeof(complex), static_cast<size_t>(nylOut) * pz,
                        cudaMemcpyDeviceToDevice));
    if (nylOut > 0)
      CK(execC2R(plan1B, c1, out));
  }
};

