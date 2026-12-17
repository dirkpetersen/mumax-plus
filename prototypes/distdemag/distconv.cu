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

#include "distfft.cuh"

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
