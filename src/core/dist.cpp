#include "dist.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cudaerror.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "gpumemorypool.hpp"
#include "system.hpp"

#ifdef MUMAX_MPI
#include <mpi.h>
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>  // Open MPI: MPIX_Query_cuda_support
#endif
#endif

DistTimers& distTimers() {
  static DistTimers timers;
  return timers;
}

bool distTiming() {
  static const bool on = [] {
    const char* env = std::getenv("MUMAXPLUS_DIST_TIMERS");
    return env && std::string(env) == "1";
  }();
  return on;
}

double distClock() {
  cudaDeviceSynchronize();  // no throw: also called in a destructor
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int splitStart(int n, int P, int r) {
  return r * (n / P) + (r < n % P ? r : n % P);
}

int splitCount(int n, int P, int r) {
  return n / P + (r < n % P ? 1 : 0);
}

void sliceRows(const void* global,
               void* local,
               size_t elemSize,
               int ncomp,
               int3 n,
               int y0,
               int nyLocal) {
  auto src = static_cast<const char*>(global);
  auto dst = static_cast<char*>(local);
  size_t row = elemSize * n.x;
  for (int c = 0; c < ncomp; c++)
    for (int z = 0; z < n.z; z++)
      for (int yl = 0; yl < nyLocal; yl++) {
        int y = ((y0 + yl) % n.y + n.y) % n.y;
        std::memcpy(dst + ((static_cast<size_t>(c) * n.z + z) * nyLocal + yl) * row,
                    src + ((static_cast<size_t>(c) * n.z + z) * n.y + y) * row, row);
      }
}

#ifndef MUMAX_MPI

void distInit() {
  for (const char* var : {"OMPI_COMM_WORLD_SIZE", "PMI_SIZE"}) {
    const char* size = std::getenv(var);
    if (size && std::atoi(size) > 1)
      throw std::runtime_error(
          "mumax+ was built without MPI: build it with MUMAXPLUS_MPI=1 to run a "
          "distributed world");
  }
}
int distRank() {
  return 0;
}
int distSize() {
  return 1;
}
void distAbort(int code) {
  std::exit(code);
}
bool distCudaAware() {
  return false;
}
real distMax(real value) {
  return value;
}
real distSum(real value) {
  return value;
}
void exchangeHalo(const Field&) {}
void gatherRows(const void* local,
                void* global,
                size_t elemSize,
                int ncomp,
                int3 n,
                int,
                int,
                int,
                int,
                bool) {
  std::memcpy(global, local, elemSize * ncomp * n.x * n.y * n.z);
}
void writeOvfRows(const Field&,
                  const std::string&,
                  const std::string&,
                  const std::string&) {
  throw std::runtime_error("writeOvfRows needs a build with MPI");
}

#else

#if FP_PRECISION == SINGLE
#define MPI_REAL_T MPI_FLOAT
#else
#define MPI_REAL_T MPI_DOUBLE
#endif

static std::string mpiError(int code) {
  char text[MPI_MAX_ERROR_STRING];
  int length = 0;
  MPI_Error_string(code, text, &length);
  return std::string(text, length);
}

static void check(int code) {
  if (code != MPI_SUCCESS)
    throw std::runtime_error("MPI error " + std::to_string(code) + ": " +
                             mpiError(code));
}

// One GPU per rank: the rank on its node picks one of the GPUs that the rank
// can see. With one visible GPU (CUDA_VISIBLE_DEVICES per rank) this is GPU 0.
static void selectDevice() {
  MPI_Comm node;
  check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                            &node));
  int localRank;
  check(MPI_Comm_rank(node, &localRank));
  check(MPI_Comm_free(&node));
  int count, current;
  checkCudaError(cudaGetDeviceCount(&count));
  if (count < 1)
    throw std::runtime_error("no GPU found for MPI rank " + std::to_string(distRank()));
  checkCudaError(cudaGetDevice(&current));
  int device = localRank % count;
  if (device != current && (cudaStreamCreated() || !memoryPool.empty()))
    throw std::runtime_error(
        "create the distributed World before any other World: this MPI rank must "
        "use GPU " +
        std::to_string(device) + ", but mumax+ already works on GPU " +
        std::to_string(current));
  checkCudaError(cudaSetDevice(device));
}

void distInit() {
  int started;
  check(MPI_Initialized(&started));
  if (!started) {
    check(MPI_Init(nullptr, nullptr));
    std::atexit([] {
      int done;
      MPI_Finalized(&done);
      if (!done)
        MPI_Finalize();
    });
  }
  static bool deviceSelected = false;
  if (!deviceSelected && distSize() > 1)
    selectDevice();
  deviceSelected = true;
}

bool distCudaAware() {
  int started;
  MPI_Initialized(&started);
  if (!started)
    return false;  // the query needs MPI: do not keep this answer
  static const bool aware = [] {
    if (const char* env = std::getenv("MUMAXPLUS_CUDA_AWARE")) {
      std::string value(env);
      if (value != "0" && value != "1")
        throw std::runtime_error("MUMAXPLUS_CUDA_AWARE should be 0 or 1, not '" +
                                 value + "'");
      return value == "1";
    }
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
    return MPIX_Query_cuda_support() == 1;
#else
    return false;
#endif
  }();
  return aware;
}
int distRank() {
  int r = 0, started;
  MPI_Initialized(&started);
  if (started)
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}
int distSize() {
  int p = 1, started;
  MPI_Initialized(&started);
  if (started)
    MPI_Comm_size(MPI_COMM_WORLD, &p);
  return p;
}
void distAbort(int code) {
  int started;
  MPI_Initialized(&started);
  if (started)
    MPI_Abort(MPI_COMM_WORLD, code);
  std::exit(code);
}
real distMax(real value) {
  real result;
  check(MPI_Allreduce(&value, &result, 1, MPI_REAL_T, MPI_MAX, MPI_COMM_WORLD));
  return result;
}
real distSum(real value) {
  // in double, so the sum over ranks adds no rounding of its own in fp32
  double v = value, result;
  check(MPI_Allreduce(&v, &result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD));
  return static_cast<real>(result);
}

void exchangeHalo(const Field& f) {
  const System& s = *f.system();
  if (!s.isSplit())
    return;
  int3 n = f.grid().size();  // local grid, halo rows included
  int lo = s.haloLo(), hi = s.haloHi(), owned = n.y - lo - hi;
  int P = distSize(), r = distRank();
  // the neighbour sends nothing (MPI_PROC_NULL) at an open edge
  int up = hi > 0 ? (r + 1) % P : MPI_PROC_NULL;
  int down = lo > 0 ? (r - 1 + P) % P : MPI_PROC_NULL;
  size_t width = sizeof(real) * n.x * HALO, pitch = sizeof(real) * n.x * n.y;
  size_t size = static_cast<size_t>(n.x) * HALO * n.z;
  int count = static_cast<int>(size);
  DistTimer timer(distTimers().halo);
  // CUDA-aware MPI sends the rows from GPU buffers, else they go through the host
  bool aware = distCudaAware();
  std::vector<real> hostSend, hostRecv;
  GpuBuffer<real> gpuSend, gpuRecv;
  if (aware) {
    gpuSend.allocate(size);
    gpuRecv.allocate(size);
  } else {
    hostSend.resize(size);
    hostRecv.resize(size);
  }
  real* sendBuf = aware ? gpuSend.get() : hostSend.data();
  real* recvBuf = aware ? gpuRecv.get() : hostRecv.data();
  auto toBuf = aware ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  auto fromBuf = aware ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  // send HALO rows from `from` to rank `dest`, receive rows from rank `src` into `to`
  auto sendrecv = [&](const real* from, int dest, int tag, int src, real* to) {
    if (dest != MPI_PROC_NULL)
      checkCudaError(cudaMemcpy2D(sendBuf, width, from, pitch, width, n.z, toBuf));
    // a device to device copy does not wait: MPI must see the packed rows, and
    // the last copy out of recvBuf must be done
    if (aware)
      checkCudaError(cudaDeviceSynchronize());
    check(MPI_Sendrecv(sendBuf, count, MPI_REAL_T, dest, tag, recvBuf, count,
                       MPI_REAL_T, src, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    if (src != MPI_PROC_NULL)
      checkCudaError(cudaMemcpy2D(to, pitch, recvBuf, width, width, n.z, fromBuf));
  };
  auto rows = [&](real* base, int y) { return base + static_cast<size_t>(y) * n.x; };
  for (int c = 0; c < f.ncomp(); c++) {
    real* d = f.device_ptr(c);
    // top owned rows go up, into the low halo of the next rank
    sendrecv(rows(d, lo + owned - HALO), up, 0, down, rows(d, 0));
    // bottom owned rows go down, into the high halo of the previous rank
    sendrecv(rows(d, lo), down, 1, up, rows(d, lo + owned));
  }
}

void gatherRows(const void* local,
                void* global,
                size_t elemSize,
                int ncomp,
                int3 n,
                int y0Owned,
                int haloLo,
                int nOwned,
                int nyLocal,
                bool toAll) {
  auto src = static_cast<const char*>(local);
  auto dst = static_cast<char*>(global);
  size_t row = elemSize * n.x, plane = row * n.y;
  if (!toAll) {
    // rank 0 receives the owned rows of every rank; the others need no global buffer
    // counted in x rows, so that the counts stay small for large planes
    int P = distSize(), rank = distRank();
    std::vector<int> counts(P), displs(P);
    for (int r = 0; r < P; r++) {
      counts[r] = splitCount(n.y, P, r);
      displs[r] = splitStart(n.y, P, r);
    }
    MPI_Datatype rowType;
    check(MPI_Type_contiguous(static_cast<int>(row), MPI_BYTE, &rowType));
    check(MPI_Type_commit(&rowType));
    for (size_t p = 0; p < static_cast<size_t>(ncomp) * n.z; p++)
      check(MPI_Gatherv(src + (p * nyLocal + haloLo) * row, nOwned, rowType,
                        rank == 0 ? dst + p * plane : nullptr, counts.data(),
                        displs.data(), rowType, 0, MPI_COMM_WORLD));
    MPI_Type_free(&rowType);
    return;
  }
  std::memset(dst, 0, plane * n.z * ncomp);
  for (int c = 0; c < ncomp; c++)
    for (int z = 0; z < n.z; z++)
      std::memcpy(dst + (static_cast<size_t>(c) * n.z + z) * plane + y0Owned * row,
                  src + ((static_cast<size_t>(c) * n.z + z) * nyLocal + haloLo) * row,
                  nOwned * row);
  // shortcut: every rank gets the whole array (bitwise OR of disjoint rows);
  // write per-rank files when the global array no longer fits in host memory.
  for (size_t p = 0; p < static_cast<size_t>(ncomp) * n.z; p++)
    check(MPI_Allreduce(MPI_IN_PLACE, dst + p * plane, static_cast<int>(plane),
                        MPI_BYTE, MPI_BOR, MPI_COMM_WORLD));
}

void writeOvfRows(const Field& f,
                  const std::string& path,
                  const std::string& header,
                  const std::string& footer) {
  MPI_File fh = MPI_FILE_NULL;
  MPI_Datatype row = MPI_DATATYPE_NULL, view = MPI_DATATYPE_NULL;
  try {
    const System& s = *f.system();
    int3 n = s.globalGrid().size();
    int nyLocal = f.grid().size().y, lo = s.haloLo();
    int owned = nyLocal - lo - s.haloHi(), ncomp = f.ncomp();
    // owned rows from (component, z, y, x) to the OVF order (z, y, x, component)
    std::vector<real> local = f.getData();
    std::vector<float> rows(static_cast<size_t>(n.z) * owned * n.x * ncomp);
    size_t i = 0;
    for (int z = 0; z < n.z; z++)
      for (int y = lo; y < lo + owned; y++)
        for (int x = 0; x < n.x; x++)
          for (int c = 0; c < ncomp; c++)
            rows[i++] = static_cast<float>(
                local[((static_cast<size_t>(c) * n.z + z) * nyLocal + y) * n.x + x]);

    int code = MPI_File_open(MPI_COMM_WORLD, path.c_str(),
                             MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    if (code != MPI_SUCCESS)
      throw std::runtime_error("cannot open " + path + ": " + mpiError(code));
    check(MPI_File_set_size(fh, 0));  // an older, longer file must not leave a tail
    MPI_Offset dataStart = header.size();
    MPI_Offset dataEnd =
        dataStart + static_cast<MPI_Offset>(sizeof(float)) * ncomp * n.x * n.y * n.z;
    if (distRank() == 0) {
      check(MPI_File_write_at(fh, 0, header.data(), static_cast<int>(header.size()),
                              MPI_BYTE, MPI_STATUS_IGNORE));
      check(MPI_File_write_at(fh, dataEnd, footer.data(),
                              static_cast<int>(footer.size()), MPI_BYTE,
                              MPI_STATUS_IGNORE));
    }
    // one x row of all components is the unit, so counts stay small for large grids
    check(MPI_Type_contiguous(ncomp * n.x, MPI_FLOAT, &row));
    check(MPI_Type_commit(&row));
    int sizes[2] = {n.z, n.y}, sub[2] = {n.z, owned}, start[2] = {0, s.ownedStart()};
    check(MPI_Type_create_subarray(2, sizes, sub, start, MPI_ORDER_C, row, &view));
    check(MPI_Type_commit(&view));
    check(MPI_File_set_view(fh, dataStart, row, view, "native", MPI_INFO_NULL));
    check(MPI_File_write_all(fh, rows.data(), n.z * owned, row, MPI_STATUS_IGNORE));
  } catch (const std::exception& e) {
    // a failure on one rank would hang the others in the next collective call,
    // also when the script catches the error: stop all ranks
    std::fprintf(stderr, "mumax+: save_ovf on rank %d failed: %s\n", distRank(),
                 e.what());
    std::fflush(stderr);
    distAbort(1);
  }
  MPI_Type_free(&view);
  MPI_Type_free(&row);
  check(MPI_File_close(&fh));
  check(MPI_Barrier(MPI_COMM_WORLD));  // the file is whole when any rank returns
}

#endif
