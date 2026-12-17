// Prototype: the demag convolution of mumax-plus, split over MPI ranks.
//
// The source magnet (nx, ny, nz) and the destination magnet (dx, dy, dz; the
// same for the demag field) are split along y in uneven blocks, one per rank.
// The padded grid (px, py, pz) follows StrayFieldKernel::kernelGrid: m sits
// in the first cells of each axis, h is read from the last cells.
//
// Forward:  pad in z and x only, 2D R2C FFT over (z, x) per local y row,
//           Alltoallv transpose to uneven slabs in the complex x axis, zero
//           fill of the y padding at the receiver, 1D FFT along y.
// Multiply: h_i = sum_j K_ij m_j (K symmetric, 6 components).
// Backward: the reverse; each rank gets back only its own output rows.
//
// Check: "ref" compares with one 3D FFT convolution on rank 0 (small grids
// only). "delta" and "corner" use K = shifted identity and every rank checks
// its own rows (any grid size): with delta, h must equal m; with corner, h is
// m[0] in the last destination cell and 0 elsewhere, which fails if the
// padded grid is too small and the convolution wraps around.
//
// shortcut: all-to-all goes through host memory, so any MPI works; use
// CUDA-aware MPI or NCCL when the speed over many GPUs matters.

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

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Comm cm;
  MPI_Comm_size(MPI_COMM_WORLD, &cm.P);
  MPI_Comm_rank(MPI_COMM_WORLD, &cm.rank);
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  if (ndev < 1)
    CK(1);
  MPI_Comm node;  // node-local rank picks the GPU, also with several nodes
  CK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node));
  int nodeRank;
  CK(MPI_Comm_rank(node, &nodeRank));
  CK(cudaSetDevice(nodeRank % ndev));

  if (argc < 5) {
    if (cm.rank == 0)
      std::fprintf(stderr, "usage: distconv nx ny nz ref|delta|corner [reps [dx dy dz [skew]]]\n"
                           "  n: source magnet, d: destination magnet (default: same)\n"
                           "  skew: no source rows on rank 0, no destination rows on the last\n");
    MPI_Finalize();
    return 1;
  }
  int nx = std::atoi(argv[1]), ny = std::atoi(argv[2]), nz = std::atoi(argv[3]);
  const char* mode = argv[4];
  bool delta = std::strcmp(mode, "delta") == 0, corner = std::strcmp(mode, "corner") == 0;
  if (!delta && !corner && std::strcmp(mode, "ref") != 0) {
    if (cm.rank == 0)
      std::fprintf(stderr, "unknown mode %s: use ref, delta or corner\n", mode);
    MPI_Finalize();
    return 1;
  }
  if (argc == 7 || argc == 8) {
    if (cm.rank == 0)
      std::fprintf(stderr, "give all three destination sizes dx dy dz\n");
    MPI_Finalize();
    return 1;
  }
  int reps = argc > 5 ? std::max(1, std::atoi(argv[5])) : 5;
  bool skew = argc > 9 && std::strcmp(argv[9], "skew") == 0;
  if (argc > 9 && !skew) {
    if (cm.rank == 0)
      std::fprintf(stderr, "unknown split %s: the only choice is skew\n", argv[9]);
    MPI_Finalize();
    return 1;
  }
  int dx = argc > 8 ? std::atoi(argv[6]) : nx;
  int dy = argc > 8 ? std::atoi(argv[7]) : ny;
  int dz = argc > 8 ? std::atoi(argv[8]) : nz;
  int px = paddedSize(nx, dx), py = paddedSize(ny, dy), pz = paddedSize(nz, dz);
  if (std::min({nx, ny, nz, dx, dy, dz}) < 1) {
    if (cm.rank == 0)
      std::fprintf(stderr, "need sizes >= 1\n");
    MPI_Finalize();
    return 1;
  }

  // source rows in, destination rows out; skew: no source rows on the first
  // rank and no destination rows on the last rank
  DistFFT fm(cm, rowSplit(ny, cm.P, skew, 0), rowSplit(dy, cm.P, skew, cm.P - 1), py, pz,
             px);
  int nyl = fm.nyl, nylOut = fm.nylOut;
  long nM = static_cast<long>(nyl) * nz * nx;     // local source cells
  long nH = static_cast<long>(nylOut) * dz * dx;  // local destination cells
  long nR = static_cast<long>(std::max(nyl, nylOut)) * pz * px;  // padded (z, x) buffer
  complex *kf, *packed;
  CK(cudaMalloc(&kf, 6 * fm.slab * sizeof(complex)));

  // Kernel: real space on this rank's padded rows, transform, then free the
  // real-space kernel and its plans before the m and h buffers are made.
  {
    // kernel rows (whole padded grid), forward only
    DistFFT fk(cm, rowSplit(py, cm.P, false, 0), std::vector<int>(cm.P, 0), py, pz, px);
    if (fk.slab != fm.slab)  // same xc split, so the same k-space layout
      CK(1);
    long nK = static_cast<long>(fk.nyl) * pz * px;
    nK += nK % 2;  // cuFFT needs each component aligned to a complex value
    real* k;
    CK(cudaMalloc(&k, 6 * nK * sizeof(real)));
    CK(cudaMalloc(&packed, std::max(fk.stage1, fk.slab) * sizeof(complex)));
    k_fillK<<<blocks(nK), 256>>>(k, nK, static_cast<long>(fk.rowStart[cm.rank]) * pz * px,
                                 delta || corner, pz, px,
                                 corner ? py - 1 : py - dy, corner ? pz - 1 : pz - dz,
                                 corner ? px - 1 : px - dx);
    for (int c = 0; c < 6; c++)
      fk.forward(k + c * nK, kf + c * fk.slab, packed);
    CK(cudaFree(k));
    CK(cudaFree(packed));
  }

  real *m, *h, *r;
  complex* mf;
  CK(cudaMalloc(&packed, std::max(fm.stage1, fm.slab) * sizeof(complex)));
  CK(cudaMalloc(&m, 3 * nM * sizeof(real)));
  CK(cudaMalloc(&h, 3 * nH * sizeof(real)));
  CK(cudaMalloc(&r, nR * sizeof(real)));
  CK(cudaMalloc(&mf, 3 * fm.slab * sizeof(complex)));

  k_fillM<<<blocks(nM), 256>>>(m, nM, nyl, nx, fm.rowStart[cm.rank], ny);
  real scale = real(1) / (static_cast<real>(px) * py * pz);
  long nRin = static_cast<long>(nyl) * pz * px;

  double t = 0;
  for (int rep = 0; rep <= reps; rep++) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int c = 0; c < 3; c++) {
      k_pad<<<blocks(nRin), 256>>>(r, m + c * nM, nRin, nyl, nz, nx, pz, px);
      fm.forward(r, mf + c * fm.slab, packed);
    }
    k_apply<<<blocks(fm.slab), 256>>>(mf, mf, kf, fm.slab);
    for (int c = 0; c < 3; c++) {
      fm.backward(mf + c * fm.slab, r, packed, py - dy);
      k_unpad<<<blocks(nH), 256>>>(h + c * nH, r, nH, nylOut, dz, dx, pz, px, scale);
    }
    CK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    if (rep > 0)  // the first run is the warm-up
      t += MPI_Wtime() - t0;
  }

  std::vector<real> hLocal(3 * nH), want;
  CK(cudaMemcpy(hLocal.data(), h, 3 * nH * sizeof(real), cudaMemcpyDeviceToHost));
  double maxDiff = 0, maxRef = 0;
  auto compare = [&](const std::vector<real>& got, const std::vector<real>& ref) {
    for (size_t i = 0; i < ref.size(); i++) {
      double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
      if (!(d <= maxDiff))  // NaN becomes infinity, so it stays and fails
        maxDiff = std::isnan(d) ? INFINITY : d;
      maxRef = std::fmax(maxRef, std::fabs(ref[i]));
    }
  };

  if (delta || corner) {
    // delta: h at destination cell i must equal m at source cell i (0 outside
    // the source). corner: h is m[0] in the last destination cell, else 0.
    // Computed here from the test values, checked by every rank.
    want.resize(3 * nH);
    for (int c = 0; c < 3; c++)
      for (long z = 0; z < dz; z++)
        for (int yl = 0; yl < nylOut; yl++)
          for (int x = 0; x < dx; x++) {
            long y = fm.outStart[cm.rank] + yl;
            bool inSrc = z < nz && y < ny && x < nx;
            bool last = z == dz - 1 && y == dy - 1 && x == dx - 1;
            real v = corner ? (last ? testValue(0, c, 1) : real(0))
                            : (inSrc ? testValue((z * ny + y) * nx + x, c, 1) : real(0));
            want[c * nH + (z * nylOut + yl) * dx + x] = v;
          }
    compare(hLocal, want);
    double local[2] = {maxDiff, maxRef}, global[2];
    CK(MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
    maxDiff = global[0];
    maxRef = global[1];
  } else {  // gather h on rank 0 and compare with one 3D FFT convolution
    long nAll = static_cast<long>(ny) * nz * nx;    // source cells
    long nAllD = static_cast<long>(dy) * dz * dx;  // destination cells
    std::vector<int> counts, displs;
    for (int q = 0; q < cm.P; q++) {
      counts.push_back(fm.outCount[q] * dz * dx);
      displs.push_back(fm.outStart[q] * dz * dx);
    }
    std::vector<real> blocksAll(cm.rank == 0 ? 3 * nAllD : 0), hAll(blocksAll.size());
    for (int c = 0; c < 3; c++)
      CK(MPI_Gatherv(hLocal.data() + c * nH, static_cast<int>(nH), MPI_REAL_T,
                     cm.rank == 0 ? blocksAll.data() + c * nAllD : nullptr, counts.data(),
                     displs.data(), MPI_REAL_T, 0, MPI_COMM_WORLD));
    // rank q sent [z][rows of q][x]; put it in the global Field layout [z][y][x]
    if (cm.rank == 0)
      for (int c = 0; c < 3; c++)
        for (int q = 0; q < cm.P; q++)
          for (long z = 0; z < dz; z++)
            for (int yl = 0; yl < fm.outCount[q]; yl++)
              for (int x = 0; x < dx; x++)
                hAll[c * nAllD + (z * dy + fm.outStart[q] + yl) * dx + x] =
                    blocksAll[c * nAllD + displs[q] + (z * fm.outCount[q] + yl) * dx + x];
    if (cm.rank == 0) {
      long nP = static_cast<long>(py) * pz * px, nc = static_cast<long>(py) * pz * (px / 2 + 1);
      nP += nP % 2;  // component stride aligned to a complex value for cuFFT
      real *M, *K, *MP, *H;
      complex *MF, *KF;
      CK(cudaMalloc(&M, 3 * nAll * sizeof(real)));
      CK(cudaMalloc(&MP, 3 * nP * sizeof(real)));
      CK(cudaMalloc(&K, 6 * nP * sizeof(real)));
      CK(cudaMalloc(&H, 3 * nAllD * sizeof(real)));
      CK(cudaMalloc(&MF, 3 * nc * sizeof(complex)));
      CK(cudaMalloc(&KF, 6 * nc * sizeof(complex)));
      k_fillM<<<blocks(nAll), 256>>>(M, nAll, ny, nx, 0, ny);
      k_fillK<<<blocks(nP), 256>>>(K, nP, 0, false, pz, px, 0, 0, 0);
      cufftHandle pf, pb;
      CK(cufftPlan3d(&pf, py, pz, px, R2C));
      CK(cufftPlan3d(&pb, py, pz, px, C2R));
      for (int c = 0; c < 3; c++) {
        long nRows = static_cast<long>(ny) * pz * px;  // the memset fills the other rows
        k_pad<<<blocks(nRows), 256>>>(MP + c * nP, M + c * nAll, nRows, ny, nz, nx, pz,
                                      px);
        // k_pad pads z and x; rows ny .. py-1 must be zero too
        CK(cudaMemset(MP + c * nP + static_cast<long>(ny) * pz * px, 0,
                      static_cast<long>(py - ny) * pz * px * sizeof(real)));
        CK(execR2C(pf, MP + c * nP, MF + c * nc));
      }
      for (int c = 0; c < 6; c++)
        CK(execR2C(pf, K + c * nP, KF + c * nc));
      k_applyRef<<<blocks(nc), 256>>>(MF, MF, KF, nc);
      for (int c = 0; c < 3; c++) {
        CK(execC2R(pb, MF + c * nc, MP + c * nP));
        // unpad also in y: the last dy rows
        k_unpad<<<blocks(nAllD), 256>>>(H + c * nAllD,
                                        MP + c * nP + static_cast<long>(py - dy) * pz * px,
                                        nAllD, dy, dz, dx, pz, px, scale);
      }
      want.resize(3 * nAllD);
      CK(cudaMemcpy(want.data(), H, 3 * nAllD * sizeof(real), cudaMemcpyDeviceToHost));
      compare(hAll, want);
    }
  }

  if (cm.rank == 0) {
    double rel = maxDiff / maxRef;
    bool ok = rel < tolerance;  // also false for NaN
    std::printf("src %dx%dx%d, dst %dx%dx%d, padded %dx%dx%d, %d ranks, %d GPUs, %s%s: %.3f "
                "ms per convolution, max error / max |h| = %.2e %s (%s)\n",
                nx, ny, nz, dx, dy, dz, px, py, pz, cm.P, ndev, mode, skew ? " skew" : "",
                1e3 * t / reps, rel, ok ? "OK" : "FAIL", sizeof(real) == 8 ? "fp64" : "fp32");
    if (!ok) {
      std::fflush(stdout);  // MPI_Abort must not lose the FAIL line
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
  }
  MPI_Finalize();
  return 0;
}
