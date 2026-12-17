// Prototype check with the real mumax-plus code: the stray field of a
// ferromagnet computed by the distributed convolution (distfft.cuh) must equal
// the one-GPU FFT stray field of mumax-plus (StrayField, METHOD_FFT).
//
// Every rank computes only its own rows of the demag kernel with
// StrayFieldKernel on a sub-grid. Every rank also builds the full one-GPU
// world for the reference and to read its rows of m, so this check is for
// small grids.
//
// usage: distreal nx ny nz [dx dy dz] [pbc]
//   source magnet; optional destination magnet beside it (stray field);
//   pbc: periodic in x and y.
//
// Links the static libraries of a mumax-plus build (see README.md).

#include "datatypes.hpp"
#if FP_PRECISION == DOUBLE
#define FP64
#endif
#include "distfft.cuh"

#include <memory>
#include <string>

#include "constants.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "grid.hpp"
#include "mumaxworld.hpp"
#include "strayfield.hpp"
#include "strayfieldkernel.hpp"
#include "variable.hpp"

// Same values on every rank.
static real testValue(long idx, int comp) {
  unsigned h = static_cast<unsigned>(idx) * 2654435761u + comp * 97u + 7919u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return (h & 0xffff) / real(32768) - 1;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  Comm cm;
  MPI_Comm_size(MPI_COMM_WORLD, &cm.P);
  MPI_Comm_rank(MPI_COMM_WORLD, &cm.rank);
  int ndev = 0;
  CK(cudaGetDeviceCount(&ndev));
  if (ndev < 1)
    CK(1);
  MPI_Comm node;
  CK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node));
  int nodeRank;
  CK(MPI_Comm_rank(node, &nodeRank));
  CK(cudaSetDevice(nodeRank % ndev));

  bool pbc = argc > 1 && std::string(argv[argc - 1]) == "pbc";
  if (pbc)
    argc--;
  if (argc != 4 && argc != 7) {
    if (cm.rank == 0)
      std::fprintf(stderr, "usage: distreal nx ny nz [dx dy dz] [pbc]\n");
    MPI_Finalize();
    return 1;
  }
  int3 ns{std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])};
  bool stray = argc == 7;
  int3 nd = stray ? int3{std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6])} : ns;
  if (std::min({ns.x, ns.y, ns.z, nd.x, nd.y, nd.z}) < 1) {
    if (cm.rank == 0)
      std::fprintf(stderr, "need sizes >= 1\n");
    MPI_Finalize();
    return 1;
  }

  // One-GPU mumax-plus world on every rank: reference and source of m.
  real3 cellsize{1e-9, 1.3e-9, 0.7e-9};
  Grid srcGrid(ns, int3{0, 0, 0});
  Grid dstGrid = stray ? Grid(nd, int3{ns.x + 3, -2, 1}) : srcGrid;  // beside the source
  // pbc: a tight master grid (both magnets fit), so the images are close and count
  Grid master(int3{ns.x + nd.x + 3, ns.y + nd.y + 2, 0}, int3{0, -2, 0});
  std::unique_ptr<MumaxWorld> world(pbc ? new MumaxWorld(cellsize, master, int3{1, 2, 0})
                                        : new MumaxWorld(cellsize));
  GpuBuffer<bool> geometry;
  GpuBuffer<unsigned int> regions;
  Ferromagnet* src = world->addFerromagnet(srcGrid, geometry, regions, "src");
  src->msat.set(1.0);  // the convolution input is msat * m
  long nAllS = static_cast<long>(ns.x) * ns.y * ns.z;
  std::vector<real> mHost(3 * nAllS);
  for (int c = 0; c < 3; c++)
    for (long i = 0; i < nAllS; i++)
      mHost[c * nAllS + i] = testValue(i, c);
  Field mField(src->system(), 3);
  mField.setData(mHost);
  src->magnetization()->set(mField);
  mHost = src->magnetization()->field().getData();  // normalized
  StrayField sf(src, dstGrid, StrayFieldExecutor::METHOD_FFT);
  std::vector<real> hRef = sf.eval().getData();  // [c][z][y][x] of the destination

  // Distributed convolution.
  Grid kg = StrayFieldKernel::kernelGrid(dstGrid, srcGrid);
  int px = kg.size().x, py = kg.size().y, pz = kg.size().z;
  if (px != paddedSize(ns.x, nd.x) || py != paddedSize(ns.y, nd.y) ||
      pz != paddedSize(ns.z, nd.z))
    CK(1);  // the prototype layout assumes the mumax-plus padded size
  DistFFT fm(cm, rowSplit(ns.y, cm.P, false, 0), rowSplit(nd.y, cm.P, false, 0), py, pz, px);
  int nyl = fm.nyl, nylOut = fm.nylOut;
  long nM = static_cast<long>(nyl) * ns.z * ns.x;
  long nH = static_cast<long>(nylOut) * nd.z * nd.x;
  long nR = static_cast<long>(std::max(nyl, nylOut)) * pz * px;
  complex *kf, *packed;
  real* r;
  CK(cudaMalloc(&kf, 6 * fm.slab * sizeof(complex)));

  {
    // This rank's kernel rows, computed by mumax-plus on a sub-grid.
    DistFFT fk(cm, rowSplit(py, cm.P, false, 0), std::vector<int>(cm.P, 0), py, pz, px);
    int rows = fk.nyl;
    long nK = static_cast<long>(rows) * pz * px;
    CK(cudaMalloc(&r, std::max(nK, nR) * sizeof(real)));
    CK(cudaMalloc(&packed, std::max(fk.stage1, fk.slab) * sizeof(complex)));
    std::unique_ptr<StrayFieldKernel> part;
    if (rows > 0)
      part.reset(new StrayFieldKernel(
          Grid(int3{px, rows, pz}, kg.origin() + int3{0, fk.rowStart[cm.rank], 0}),
          world.get(), sf.order(), sf.eps(), sf.switchingradius()));
    CK(cudaDeviceSynchronize());  // the kernel was computed on the mumax-plus stream
    for (int c = 0; c < 6; c++) {
      if (rows > 0) {  // Field [z][rows][x] -> FFT buffer [rows][z][x]
        k_pad<<<blocks(nK), 256>>>(r, part->field().device_ptr(c), nK, rows, pz, px, pz, px);
      }
      fk.forward(r, kf + c * fk.slab, packed);
    }
    CK(cudaFree(packed));
  }

  // This rank's rows of msat * m (msat is 1), in the Field layout [z][rows][x].
  std::vector<real> mLocal(3 * nM);
  for (int c = 0; c < 3; c++)
    for (long z = 0; z < ns.z; z++)
      for (int yl = 0; yl < nyl; yl++)
        for (int x = 0; x < ns.x; x++)
          mLocal[c * nM + (z * nyl + yl) * ns.x + x] =
              mHost[c * nAllS + (z * ns.y + fm.rowStart[cm.rank] + yl) * ns.x + x];
  real *m, *h;
  complex* mf;
  CK(cudaMalloc(&packed, std::max(fm.stage1, fm.slab) * sizeof(complex)));
  CK(cudaMalloc(&m, std::max(1L, 3 * nM) * sizeof(real)));
  CK(cudaMalloc(&h, std::max(1L, 3 * nH) * sizeof(real)));
  CK(cudaMalloc(&mf, 3 * fm.slab * sizeof(complex)));
  if (nM > 0)
    CK(cudaMemcpy(m, mLocal.data(), 3 * nM * sizeof(real), cudaMemcpyHostToDevice));

  // the prefactor of StrayFieldFFTExecutor::exec, with the 1/N of the FFT
  real scale = -MU0 / (static_cast<real>(px) * py * pz);
  long nRin = static_cast<long>(nyl) * pz * px;
  for (int c = 0; c < 3; c++) {
    k_pad<<<blocks(nRin), 256>>>(r, m + c * nM, nRin, nyl, ns.z, ns.x, pz, px);
    fm.forward(r, mf + c * fm.slab, packed);
  }
  k_apply<<<blocks(fm.slab), 256>>>(mf, mf, kf, fm.slab);
  for (int c = 0; c < 3; c++) {
    fm.backward(mf + c * fm.slab, r, packed, py - nd.y);
    k_unpad<<<blocks(nH), 256>>>(h + c * nH, r, nH, nylOut, nd.z, nd.x, pz, px, scale);
  }
  CK(cudaDeviceSynchronize());

  // Compare this rank's destination rows with the reference.
  std::vector<real> hLocal(3 * nH);
  if (nH > 0)
    CK(cudaMemcpy(hLocal.data(), h, 3 * nH * sizeof(real), cudaMemcpyDeviceToHost));
  long nAllD = static_cast<long>(nd.x) * nd.y * nd.z;
  double local[2] = {0, 0};  // max difference, max |h|
  for (int c = 0; c < 3; c++)
    for (long z = 0; z < nd.z; z++)
      for (int yl = 0; yl < nylOut; yl++)
        for (int x = 0; x < nd.x; x++) {
          real got = hLocal[c * nH + (z * nylOut + yl) * nd.x + x];
          real want = hRef[c * nAllD + (z * nd.y + fm.outStart[cm.rank] + yl) * nd.x + x];
          double d = std::fabs(static_cast<double>(got) - want);
          if (!(d <= local[0]))  // NaN becomes infinity
            local[0] = std::isnan(d) ? INFINITY : d;
          local[1] = std::fmax(local[1], std::fabs(want));
        }
  double global[2];
  CK(MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
  if (cm.rank == 0) {
    double rel = global[0] / global[1];
    // tighter than the synthetic checks: the measured error is about 2e-7 (fp32)
    bool ok = rel < (sizeof(real) == 8 ? 1e-12 : 2e-6);
    std::printf("src %dx%dx%d, dst %dx%dx%d%s, kernel grid %dx%dx%d, %d ranks: "
                "max |h - h_mumax| / max |h_mumax| = %.2e (max |h| %.6e T) %s (%s)\n",
                ns.x, ns.y, ns.z, nd.x, nd.y, nd.z, pbc ? ", pbc" : "", px, py, pz, cm.P, rel,
                global[1], ok ? "OK" : "FAIL", sizeof(real) == 8 ? "fp64" : "fp32");
    std::fflush(stdout);
    if (!ok)
      MPI_Abort(MPI_COMM_WORLD, 2);
  }
  MPI_Finalize();
  return 0;
}
