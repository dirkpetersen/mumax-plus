#include <stdexcept>

#include "field.hpp"
#include "magnet.hpp"
#include "pinnedallocator.hpp"
#include "strayfielddist.hpp"
#include "strayfieldkernel.hpp"
#include "system.hpp"

const StrayFieldKernel& StrayFieldDistExecutor::kernel() const {
  throw std::runtime_error(
      "The demag kernel is not available in a distributed world: each rank holds "
      "only its own rows");
}

#ifndef MUMAX_MPI

struct StrayFieldDistExecutor::Impl {};

StrayFieldDistExecutor::StrayFieldDistExecutor(const Magnet* magnet,
                                               std::shared_ptr<const System> system,
                                               int order,
                                               double eps,
                                               double switchingradius)
    : StrayFieldExecutor(magnet, system),
      order_(order),
      eps_(eps),
      switchingradius_(switchingradius) {
  throw std::runtime_error("mumax+ was built without MPI");
}

StrayFieldDistExecutor::~StrayFieldDistExecutor() {}

Field StrayFieldDistExecutor::exec() const {
  throw std::runtime_error("mumax+ was built without MPI");
}

#else

#include <cuda_bf16.h>
#include <cufft.h>
#include <mpi.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "constants.hpp"
#include "cudaerror.hpp"
#include "cudalaunch.hpp"
#include "dist.hpp"
#include "ferromagnet.hpp"
#include "gpubuffer.hpp"
#include "gpumemorypool.hpp"
#include "parameter.hpp"
#include "variable.hpp"
#include "world.hpp"

namespace {

#if FP_PRECISION == SINGLE
const cufftType R2C = CUFFT_R2C, C2R = CUFFT_C2R, C2C = CUFFT_C2C;
const auto execR2C = cufftExecR2C;
const auto execC2R = cufftExecC2R;
const auto execC2C = cufftExecC2C;
#else
const cufftType R2C = CUFFT_D2Z, C2R = CUFFT_Z2D, C2C = CUFFT_Z2Z;
const auto execR2C = cufftExecD2Z;
const auto execC2R = cufftExecZ2D;
const auto execC2C = cufftExecZ2Z;
#endif

void checkCufft(cufftResult result) {
  if (result != CUFFT_SUCCESS)
    throw std::runtime_error("cufft error " + std::to_string(result) +
                             " in the distributed demag");
}

void checkMpi(int code) {
  if (code != MPI_SUCCESS)
    throw std::runtime_error("MPI error " + std::to_string(code) +
                             " in the distributed demag");
}

// msat * m of the owned rows of a split Field [z][nyLocal][x] -> FFT buffer
// [nyl][pz][px], zero padded in z and x (and zero outside the geometry).
__global__ void k_padSplit(real* out,
                           CuField m,
                           CuParameter msat,
                           int comp,
                           long n,
                           int haloLo,
                           int pz,
                           int px) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  int3 size = m.system.grid.size();
  int x = i % px;
  int z = (i / px) % pz;
  int yl = i / (static_cast<long>(px) * pz);
  real value = 0;
  if (z < size.z && x < size.x) {
    int idx = (z * size.y + haloLo + yl) * size.x + x;
    if (m.cellInGeometry(idx))
      value = msat.valueAt(idx) * m.valueAt(idx, comp);
  }
  out[i] = value;
}

// FFT buffer [nyl][pz][px] -> owned rows of a split Field, from the last cells
// of the padded grid, scaled; zero outside the geometry.
__global__ void k_unpadSplit(CuField h,
                             const real* in,
                             int comp,
                             long n,
                             int haloLo,
                             int nOwned,
                             int pz,
                             int px,
                             real scale) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  int3 size = h.system.grid.size();
  int x = i % size.x;
  int yl = (i / size.x) % nOwned;
  int z = i / (static_cast<long>(size.x) * nOwned);
  int idx = (z * size.y + haloLo + yl) * size.x + x;
  real value =
      scale *
      in[(static_cast<long>(yl) * pz + (pz - size.z + z)) * px + (px - size.x + x)];
  h.setValueInCell(idx, comp, h.cellInGeometry(idx) ? value : real(0));
}

// rows of a kernel component [pz][rows][px] (Field layout) -> [rows][pz][px]
__global__ void k_kernelRows(real* out,
                             const real* in,
                             long n,
                             int rows,
                             int pz,
                             int px) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  int x = i % px;
  int z = (i / px) % pz;
  long y = i / (static_cast<long>(px) * pz);
  out[i] = in[(static_cast<long>(z) * rows + y) * px + x];
}

// h = K m for the 3 components, K symmetric in the order xx, yy, zz, xy, xz, yz.
// With nk = 4 (a 2D kernel) xz and yz are zero and not stored.
__global__ void k_applyKernel(complex* hm, const complex* k, long n, int nk) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;
  const int sym[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
  complex mm[3] = {hm[i], hm[n + i], hm[2 * n + i]};  // read all first: in place
  for (int a = 0; a < 3; a++) {
    complex s = {0, 0};
    for (int b = 0; b < 3; b++) {
      if (sym[a][b] >= nk)
        continue;
      complex kk = k[sym[a][b] * n + i];
      s.x += kk.x * mm[b].x - kk.y * mm[b].y;
      s.y += kk.x * mm[b].y + kk.y * mm[b].x;
    }
    hm[a * n + i] = s;
  }
}

// Halved precision for the all-to-all (MUMAXPLUS_HALF_TRANSFER=1): bfloat16 in
// a single precision build (the range of float, so no scaling), else float.
#if FP_PRECISION == SINGLE
using lowp = __nv_bfloat162;
__device__ lowp toLow(complex v) {
  return __floats2bfloat162_rn(v.x, v.y);
}
__device__ complex fromLow(lowp v) {
  float2 f = __bfloat1622float2(v);
  return {f.x, f.y};
}
#else
using lowp = float2;
__device__ lowp toLow(complex v) {
  return make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
}
__device__ complex fromLow(lowp v) {
  return {v.x, v.y};
}
#endif

__global__ void k_toLow(lowp* out, const complex* in, long n) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i < n)
    out[i] = toLow(in[i]);
}

__global__ void k_fromLow(complex* out, const lowp* in, long n) {
  long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
  if (i < n)
    out[i] = fromLow(in[i]);
}

bool halfTransfer() {
  static const bool on = [] {
    const char* env = std::getenv("MUMAXPLUS_HALF_TRANSFER");
    if (!env || std::string(env) == "0")
      return false;
    if (std::string(env) != "1")
      throw std::runtime_error("MUMAXPLUS_HALF_TRANSFER should be 0 or 1, not '" +
                               std::string(env) + "'");
    return true;
  }();
  return on;
}

std::vector<int> rowCounts(int n, int P) {
  std::vector<int> count(P);
  for (int r = 0; r < P; r++)
    count[r] = splitCount(n, P, r);
  return count;
}

// Distributed 3D FFT of a padded grid split along y (from
// prototypes/distdemag/distfft.cuh): local 2D R2C FFTs over (z, x) per row,
// an all-to-all to slabs of complex x columns, then 1D FFTs along y.
class DistFFT {
 public:
  int P, rank, py, pz, px, pxc;
  std::vector<int> rowStart, rowCount;  // input rows per rank
  std::vector<int> outStart, outCount;  // output rows per rank
  std::vector<int> xcStart, xcCount;    // complex x columns per rank
  int nyl, nylOut, nxs;                 // own input rows, output rows, columns
  long stage1;                          // complex values in [max rows][pz][pxc]
  long slab;                            // complex values in [py][pz][nxs]

  // halfOk: the all-to-all may use halved precision (not for the kernel)
  DistFFT(std::vector<int> inRows,
          std::vector<int> outRows,
          int py_,
          int pz_,
          int px_,
          bool halfOk)
      : P(distSize()),
        rank(distRank()),
        py(py_),
        pz(pz_),
        px(px_),
        pxc(px_ / 2 + 1),
        rowCount(inRows),
        outCount(outRows) {
    for (int r = 0, a = 0, b = 0; r < P; a += rowCount[r], b += outCount[r], r++) {
      rowStart.push_back(a);
      outStart.push_back(b);
      xcStart.push_back(splitStart(pxc, P, r));
      xcCount.push_back(splitCount(pxc, P, r));
    }
    nyl = rowCount[rank];
    nylOut = outCount[rank];
    nxs = xcCount[rank];
    stage1 = static_cast<long>(std::max(nyl, nylOut)) * pz * pxc;
    slab = static_cast<long>(py) * pz * nxs;
    // no plans for a batch of 0: cuFFT rejects it
    int n2[2] = {pz, px}, n1[1] = {px};
    int dim = pz > 1 ? 2 : 1;
    int* nn = pz > 1 ? n2 : n1;
    // the plans run on the stream of the other kernels, as in strayfieldfft.cu
    if (nyl > 0) {
      checkCufft(cufftPlanMany(&plan1F, dim, nn, nullptr, 1, pz * px, nullptr, 1,
                               pz * pxc, R2C, nyl));
      checkCufft(cufftSetStream(plan1F, getCudaStream()));
    }
    if (nylOut > 0) {  // the kernel transform needs no backward plan
      checkCufft(cufftPlanMany(&plan1B, dim, nn, nullptr, 1, pz * pxc, nullptr, 1,
                               pz * px, C2R, nylOut));
      checkCufft(cufftSetStream(plan1B, getCudaStream()));
    }
    if (hasPlanY()) {
      int ny[1] = {py};
      int stride = pz * nxs;
      checkCufft(
          cufftPlanMany(&planY, 1, ny, ny, stride, 1, ny, stride, 1, C2C, stride));
      checkCufft(cufftSetStream(planY, getCudaStream()));
    }
    checkCudaError(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    checkCudaError(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    c1 = GpuBuffer<complex>(static_cast<size_t>(stage1));
    nccl = distNccl();
    long maxBuf = std::max(stage1, slab);
    if (!nccl && !distCudaAware()) {  // else GPU buffers are sent directly
      hostSend.resize(maxBuf);
      hostRecv.resize(maxBuf);
    }
    // as rank 0 says, so that all ranks send values of the same size
    int h = 0;  // -1: a bad value, an error on all ranks
    if (rank == 0 && halfOk && P > 1) {
      try {
        h = halfTransfer();
      } catch (const std::exception&) {
        h = -1;
      }
    }
    checkMpi(MPI_Bcast(&h, 1, MPI_INT, 0, distComm()));
    if (h < 0)
      throw std::runtime_error("MUMAXPLUS_HALF_TRANSFER should be 0 or 1");
    half = h;
    if (half) {
      lowSend = GpuBuffer<lowp>(static_cast<size_t>(maxBuf));
      lowRecv = GpuBuffer<lowp>(static_cast<size_t>(maxBuf));
    }
  }

  ~DistFFT() {
    // the last host to GPU copy can still read hostRecv
    cudaStreamSynchronize(getCudaStream());
    distNcclSync();
    // the same conditions as at creation: a plan handle of 0 can be valid
    if (nyl > 0)
      cufftDestroy(plan1F);
    if (nylOut > 0)
      cufftDestroy(plan1B);
    if (hasPlanY())
      cufftDestroy(planY);
    cudaEventDestroy(ready);
    cudaEventDestroy(done);
  }

  DistFFT(const DistFFT&) = delete;
  DistFFT& operator=(const DistFFT&) = delete;

  // n real inputs -> n complex outputs [py][pz][nxs] at out + c * slab.
  // fill(c) writes input c to `in` [nyl][pz][px] (padded in z and x). The
  // all-to-all of c runs while the GPU does the local FFT of c + 1 and the y
  // FFT of c - 1: no extra buffers.
  void forward(int n, const std::function<void(int)>& fill, real* in, complex* out,
               complex* packed) {
    auto local = [&](int c) {
      fill(c);
      if (nyl > 0)
        checkCufft(execR2C(plan1F, in, c1.get()));
    };
    // block for rank s: [nyl][pz][xc of s]
    std::vector<long> sc(P), sd(P), rc(P), rd(P);
    long pos = 0;
    for (int s = 0; s < P; s++) {
      sc[s] = static_cast<long>(nyl) * pz * xcCount[s];
      sd[s] = pos;
      pos += sc[s];
    }
    // from rank q: [rows of q][pz][nxs], in row order -> first rows of out
    long rpos = 0;
    for (int q = 0; q < P; q++) {
      rc[q] = static_cast<long>(rowCount[q]) * pz * nxs;
      rd[q] = rpos;
      rpos += rc[q];
    }
    auto yfft = [&](int c) {
      complex* o = out + c * slab;
      if (slab > rpos)  // y padding
        checkCudaError(cudaMemsetAsync(o + rpos, 0, (slab - rpos) * sizeof(complex),
                                       getCudaStream()));
      if (hasPlanY())
        checkCufft(execC2C(planY, o, o, CUFFT_FORWARD));
    };
    local(0);
    for (int c = 0; c < n; c++) {
      for (int s = 0; s < P; s++)
        if (sc[s] > 0)
          checkCudaError(cudaMemcpy2DAsync(
              packed + sd[s], xcCount[s] * sizeof(complex), c1.get() + xcStart[s],
              pxc * sizeof(complex), xcCount[s] * sizeof(complex),
              static_cast<size_t>(nyl) * pz, cudaMemcpyDeviceToDevice,
              getCudaStream()));
      alltoallv(packed, pos, sc, sd, out + c * slab, rpos, rc, rd, [&] {
        if (c + 1 < n)
          local(c + 1);
        if (c > 0)
          yfft(c - 1);
      });
    }
    yfft(n - 1);
  }

  // n complex inputs [py][pz][nxs] at in + c * slab, overwritten -> drain(c)
  // reads output c, real [nylOut][pz][px] unscaled, from `out`. Rank q gets
  // rows oy + outStart[q] ... of the result. The all-to-all of c runs while
  // the GPU does the y FFT of c + 1 and the local FFT and drain of c - 1.
  void backward(int n, complex* in, real* out, complex* packed, int oy,
                const std::function<void(int)>& drain) {
    auto yfft = [&](int c) {
      if (hasPlanY())
        checkCufft(execC2C(planY, in + c * slab, in + c * slab, CUFFT_INVERSE));
    };
    auto local = [&](int c) {
      if (nylOut > 0)
        checkCufft(execC2R(plan1B, c1.get(), out));
      drain(c);
    };
    std::vector<long> sc(P), sd(P), rc(P), rd(P);
    long rpos = 0, spos = 0;
    for (int q = 0; q < P; q++) {
      sc[q] = static_cast<long>(outCount[q]) * pz * nxs;
      sd[q] = static_cast<long>(outStart[q]) * pz * nxs;
      spos += sc[q];
    }
    for (int s = 0; s < P; s++) {
      rc[s] = static_cast<long>(nylOut) * pz * xcCount[s];
      rd[s] = rpos;
      rpos += rc[s];
    }
    yfft(0);
    for (int c = 0; c < n; c++) {
      // only the output rows oy ... are sent
      alltoallv(in + c * slab + static_cast<long>(oy) * pz * nxs, spos, sc, sd, packed,
                rpos, rc, rd, [&] {
                  if (c > 0)
                    local(c - 1);
                  if (c + 1 < n)
                    yfft(c + 1);
                });
      for (int s = 0; s < P; s++)
        if (rc[s] > 0)
          checkCudaError(cudaMemcpy2DAsync(
              c1.get() + xcStart[s], pxc * sizeof(complex), packed + rd[s],
              xcCount[s] * sizeof(complex), xcCount[s] * sizeof(complex),
              static_cast<size_t>(nylOut) * pz, cudaMemcpyDeviceToDevice,
              getCudaStream()));
    }
    local(n - 1);
  }

 private:
  bool hasPlanY() const { return py > 1 && nxs > 0; }

  // All-to-all of complex values with counts and displacements per rank. The
  // GPU work before the call fills dSend; overlap() queues GPU work that runs
  // during the MPI call and must not touch dSend or dRecv. The own block is
  // copied on the GPU. All copies are on the stream: work queued after the
  // call sees dRecv.
  void alltoallv(const complex* dSend,
                 long nSend,
                 const std::vector<long>& sc,
                 const std::vector<long>& sd,
                 complex* dRecv,
                 long nRecv,
                 const std::vector<long>& rc,
                 const std::vector<long>& rd,
                 const std::function<void()>& overlap) {
    cudaStream_t stream = getCudaStream();
    if (sc[rank] > 0)  // in full precision
      checkCudaError(cudaMemcpyAsync(dRecv + rd[rank], dSend + sd[rank],
                                     sc[rank] * sizeof(complex),
                                     cudaMemcpyDeviceToDevice, stream));
    // the blocks of the other ranks go from sBase to rBase, esz bytes a value
    const char* sBase = reinterpret_cast<const char*>(dSend);
    char* rBase = reinterpret_cast<char*>(dRecv);
    size_t esz = sizeof(complex);
    if (half) {
      if (nSend > 0)
        cudaLaunch(static_cast<int>(nSend), k_toLow, lowSend.get(), dSend, nSend);
      sBase = reinterpret_cast<const char*>(lowSend.get());
      rBase = reinterpret_cast<char*>(lowRecv.get());
      esz = sizeof(lowp);
    }
    auto fromLowRecv = [&] {  // on the stream, after the values arrived
      if (!half)
        return;
      long own = rd[rank], end = own + rc[rank];
      if (own > 0)
        cudaLaunch(static_cast<int>(own), k_fromLow, dRecv,
                   static_cast<const lowp*>(lowRecv.get()), own);
      if (nRecv > end)
        cudaLaunch(static_cast<int>(nRecv - end), k_fromLow, dRecv + end,
                   static_cast<const lowp*>(lowRecv.get() + end), nRecv - end);
    };
    if (nccl) {
      // NCCL runs on its own stream after the work queued so far, so the GPU
      // does the overlap work and the transfers at the same time
      std::vector<DistMessage> m;
      for (int r = 0; r < P; r++)
        if (r != rank)
          m.push_back({false, rBase + rd[r] * esz, rc[r] * esz, r});
      for (int r = 0; r < P; r++)
        if (r != rank)
          m.push_back({true, const_cast<char*>(sBase + sd[r] * esz), sc[r] * esz, r});
      double t0 = distTiming() ? MPI_Wtime() : 0;
      distNcclPost(m, done);
      overlap();
      if (distTiming()) {  // the transfer time, or more if the overlap is longer
        checkCudaError(cudaEventSynchronize(done));
        distTimers().alltoall += MPI_Wtime() - t0;
      }
      distNcclWait(done);  // work queued after this sees the received values
      fromLowRecv();
      return;
    }
    std::vector<int> isc, isd, irc, ird;
    for (int r = 0; r < P; r++) {
      for (long v : {sc[r], sd[r], rc[r], rd[r]})
        if (v > INT_MAX)  // shortcut: int MPI counts, use MPI_Alltoallv_c above
          throw std::runtime_error(  // 2^31 complex values per rank pair
              "distributed demag: too many values for one MPI message");
      isc.push_back(static_cast<int>(sc[r]));
      isd.push_back(static_cast<int>(sd[r]));
      irc.push_back(static_cast<int>(rc[r]));
      ird.push_back(static_cast<int>(rd[r]));
    }
    isc[rank] = irc[rank] = 0;
    bool host = !distCudaAware();
    char* hSend = reinterpret_cast<char*>(hostSend.data());
    char* hRecv = reinterpret_cast<char*>(hostRecv.data());
    // the blocks of the other ranks, which lie before and after the own block
    auto copy = [&](char* dst, const char* src, long own, long count, long n,
                    cudaMemcpyKind kind) {
      if (own > 0)
        checkCudaError(cudaMemcpyAsync(dst, src, own * esz, kind, stream));
      long end = own + count;
      if (n > end)
        checkCudaError(cudaMemcpyAsync(dst + end * esz, src + end * esz,
                                       (n - end) * esz, kind, stream));
    };
    if (host)
      copy(hSend, sBase, sd[rank], sc[rank], nSend, cudaMemcpyDeviceToHost);
    checkCudaError(cudaEventRecord(ready, stream));
    overlap();
    checkCudaError(cudaEventSynchronize(ready));
    MPI_Datatype value;  // one complex value, or one value in halved precision
    checkMpi(MPI_Type_contiguous(static_cast<int>(esz), MPI_BYTE, &value));
    checkMpi(MPI_Type_commit(&value));
    // MPI time only: a DistTimer waits for the GPU, which ends the overlap
    double t0 = distTiming() ? MPI_Wtime() : 0;
    int code = MPI_Alltoallv(host ? hSend : sBase, isc.data(), isd.data(), value,
                             host ? hRecv : rBase, irc.data(), ird.data(), value,
                             distComm());
    MPI_Type_free(&value);
    checkMpi(code);
    if (distTiming())
      distTimers().alltoall += MPI_Wtime() - t0;
    // hostRecv is free again at the next event: the copy is before it
    if (host)
      copy(rBase, hRecv, rd[rank], rc[rank], nRecv, cudaMemcpyHostToDevice);
    fromLowRecv();
  }

  cufftHandle plan1F = 0, plan1B = 0, planY = 0;
  cudaEvent_t ready;  // the send data of an all-to-all is on the GPU or host
  cudaEvent_t done;   // NCCL: the all-to-all is done
  bool nccl = false;
  bool half = false;  // send the values in halved precision
  GpuBuffer<complex> c1;
  GpuBuffer<lowp> lowSend, lowRecv;
  PinnedVector<complex> hostSend, hostRecv;  // page-locked: faster copies
};

}  // namespace

struct StrayFieldDistExecutor::Impl {
  int3 size;  // of the magnet
  int py, pz, px;
  Grid kernelGrid{int3{0, 0, 0}};
  std::unique_ptr<DistFFT> fft;
  int nk;                   // kernel components: 4 for a 2D kernel, else 6
  GpuBuffer<complex> kfft;  // nk kernel components, [py][pz][nxs] each
  bool kernelDone = false;
};

StrayFieldDistExecutor::StrayFieldDistExecutor(const Magnet* magnet,
                                               std::shared_ptr<const System> system,
                                               int order,
                                               double eps,
                                               double switchingradius)
    : StrayFieldExecutor(magnet, system),
      impl_(new Impl),
      order_(order),
      eps_(eps),
      switchingradius_(switchingradius) {
  if (magnet->system() != system || !magnet->asFM())
    throw std::runtime_error(
        "In a distributed world, only the demag field of a ferromagnet is supported");
  Grid grid = system->globalGrid();
  impl_->size = grid.size();
  impl_->kernelGrid = StrayFieldKernel::kernelGrid(grid, grid);
  int3 p = impl_->kernelGrid.size();
  impl_->px = p.x;
  impl_->py = p.y;
  impl_->pz = p.z;
  // as StrayFieldFFTExecutor::is2D: the xz and yz components are zero
  impl_->nk = p.z == 1 && impl_->kernelGrid.origin().z == 0 ? 4 : 6;
  // magnet rows: the same split as the System
  std::vector<int> rows = rowCounts(impl_->size.y, distSize());
  impl_->fft.reset(new DistFFT(rows, rows, p.y, p.z, p.x, true));
  // the kernels below are launched with int sizes
  long kernelRows = (p.y + distSize() - 1) / distSize() + 1;
  if (impl_->fft->slab > INT_MAX || kernelRows * p.z * p.x > INT_MAX)
    throw std::runtime_error("distributed demag: too many cells per rank");
}

StrayFieldDistExecutor::~StrayFieldDistExecutor() {}

Field StrayFieldDistExecutor::exec() const {
  Impl& d = *impl_;
  DistFFT& fft = *d.fft;
  DistTimer timer(distTimers().demag);
  long nPad = static_cast<long>(fft.nyl) * d.pz * d.px;
  if (!d.kernelDone) {  // in a scope: its buffers go back to the pool at the end
    // free unused blocks (such as the global geometry of the System) first
    memoryPool.releaseUnused();
    // this rank's rows of the kernel, computed on a sub-grid (the kernel only
    // depends on the absolute coordinates), then transformed
    DistFFT fk(rowCounts(d.py, fft.P), std::vector<int>(fft.P, 0), d.py, d.pz, d.px,
               false);
    long nK = static_cast<long>(fk.nyl) * d.pz * d.px;
    GpuBuffer<real> r(static_cast<size_t>(std::max(1L, nK)));
    GpuBuffer<complex> packed(static_cast<size_t>(std::max(fk.stage1, fk.slab)));
    d.kfft = GpuBuffer<complex>(static_cast<size_t>(d.nk * fk.slab));
    std::unique_ptr<StrayFieldKernel> part;
    if (fk.nyl > 0)
      part.reset(new StrayFieldKernel(
          Grid(int3{d.px, fk.nyl, d.pz},
               d.kernelGrid.origin() + int3{0, fk.rowStart[fk.rank], 0}),
          magnet_->world(), order_, eps_, switchingradius_));
    auto fill = [&](int c) {
      if (fk.nyl > 0)
        cudaLaunch(static_cast<int>(nK), k_kernelRows, r.get(),
                   static_cast<const real*>(part->field().device_ptr(c)), nK, fk.nyl,
                   d.pz, d.px);
    };
    fk.forward(d.nk, fill, r.get(), d.kfft.get(), packed.get());
  }
  if (!d.kernelDone) {
    // give the scratch memory of the kernel build back to the GPU
    memoryPool.releaseUnused();
    d.kernelDone = true;
  }

  const Ferromagnet* mag = magnet_->asFM();
  const System& s = *system_;
  int nOwned = s.grid().size().y - s.haloLo() - s.haloHi();
  GpuBuffer<real> r(static_cast<size_t>(std::max(1L, nPad)));
  GpuBuffer<complex> packed(static_cast<size_t>(std::max(fft.stage1, fft.slab)));
  GpuBuffer<complex> mf(static_cast<size_t>(3 * fft.slab));
  // owned rows only: the halo exchange of m can still be in transit
  CuField m = mag->magnetization()->fieldOwnedRows().cu();
  CuParameter msat = mag->msat.cu();
  auto fill = [&](int c) {
    if (nPad > 0)  // a rank can own no rows of a small grid
      cudaLaunch(static_cast<int>(nPad), k_padSplit, r.get(), m, msat, c, nPad,
                 s.haloLo(), d.pz, d.px);
  };
  fft.forward(3, fill, r.get(), mf.get(), packed.get());
  if (fft.slab > 0)
    cudaLaunch(static_cast<int>(fft.slab), k_applyKernel, mf.get(),
               static_cast<const complex*>(d.kfft.get()), fft.slab, d.nk);

  // the prefactor of StrayFieldFFTExecutor, with the 1/N of the inverse FFT
  real scale = -MU0 / (static_cast<real>(d.px) * d.py * d.pz);
  Field h(system_, 3, 0.0);
  long nH = static_cast<long>(nOwned) * d.size.z * d.size.x;
  auto drain = [&](int c) {
    cudaLaunch(static_cast<int>(nH), k_unpadSplit, h.cu(),
               static_cast<const real*>(r.get()), c, nH, s.haloLo(), nOwned, d.pz, d.px,
               scale);
  };
  fft.backward(3, mf.get(), r.get(), packed.get(), d.py - d.size.y, drain);
  return h;
}

#endif
