#include "dist.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cudaerror.hpp"
#include "cudastream.hpp"
#include "pinnedallocator.hpp"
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
int distSplit(int groups) {
  if (groups != 1)
    throw std::runtime_error("mpi_split needs a build with MPI");
  return 0;
}
void distAbort(int code) {
  std::exit(code);
}
bool distCudaAware() {
  return false;
}
int distBcastInt(int value) {
  return value;
}
real distMax(real value) {
  return value;
}
real distSum(real value) {
  return value;
}
void exchangeHalo(const Field&) {}
struct HaloExchange::Impl {};
HaloExchange::HaloExchange() = default;
HaloExchange::~HaloExchange() = default;
void HaloExchange::start(const Field&) {}
void HaloExchange::finish() {}
bool HaloExchange::active() const {
  return false;
}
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

// the processes of one simulation: all of them, or one group of mpi_split
static MPI_Comm comm = MPI_COMM_WORLD;
static bool worldMade = false;  // a distributed World exists: too late to split

MPI_Comm distComm() {
  return comm;
}

static void startMpi() {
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
  int worldSize;
  check(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));
  // all processes: groups of one process each also need their own GPU
  if (!deviceSelected && worldSize > 1)
    selectDevice();
  deviceSelected = true;
}

void distInit() {
  startMpi();
  worldMade = true;
}

int distSplit(int groups) {
  startMpi();
  int rank, size;
  check(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
  check(MPI_Comm_size(MPI_COMM_WORLD, &size));
  if (worldMade || comm != MPI_COMM_WORLD)
    throw std::runtime_error("call mpi_split once, before the first World");
  if (groups < 1)
    throw std::invalid_argument("mpi_split: the number of groups must be 1 or more");
  if (size % groups != 0)
    throw std::invalid_argument("mpi_split: the number of processes (" +
                                std::to_string(size) + ") must be a multiple of " +
                                "the number of groups (" + std::to_string(groups) +
                                ")");
  // consecutive ranks form a group, so a group stays on as few nodes as it can
  int group = rank / (size / groups);
  check(MPI_Comm_split(MPI_COMM_WORLD, group, rank, &comm));
  return group;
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
    // ask the library at run time: the release wheels build against an Open MPI
    // without CUDA, but can run with a CUDA-aware one (LD_PRELOAD)
#if (defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT) || \
    (defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA)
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
    MPI_Comm_rank(comm, &r);
  return r;
}
int distSize() {
  int p = 1, started;
  MPI_Initialized(&started);
  if (started)
    MPI_Comm_size(comm, &p);
  return p;
}
void distAbort(int code) {
  int started;
  MPI_Initialized(&started);
  if (started)
    MPI_Abort(MPI_COMM_WORLD, code);
  std::exit(code);
}
int distBcastInt(int value) {
  int started;
  MPI_Initialized(&started);
  if (started)
    check(MPI_Bcast(&value, 1, MPI_INT, 0, comm));
  return value;
}
real distMax(real value) {
  real result;
  check(MPI_Allreduce(&value, &result, 1, MPI_REAL_T, MPI_MAX, comm));
  return result;
}
real distSum(real value) {
  // in double, so the sum over ranks adds no rounding of its own in fp32
  double v = value, result;
  check(MPI_Allreduce(&v, &result, 1, MPI_DOUBLE, MPI_SUM, comm));
  return static_cast<real>(result);
}

struct HaloExchange::Impl {
  const Field* f = nullptr;  // the field in transit, nullptr if none
  int3 n{0, 0, 0};
  int lo = 0, owned = 0, up = MPI_PROC_NULL, down = MPI_PROC_NULL;
  size_t block = 0;  // HALO rows of all z layers of one component
  bool aware = false;
  bool nccl = false;            // NCCL moves the rows, on its own stream
  cudaEvent_t done = nullptr;   // NCCL: the rows have arrived
  // [send up, send down, receive from down, receive from up], each block * ncomp
  PinnedVector<real> host;  // page-locked: faster copies
  GpuBuffer<real> gpu;
  real* buf[4] = {nullptr, nullptr, nullptr, nullptr};
  bool unpacking = false;  // copies out of the receive buffers can be running
  MPI_Request req[4] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL, MPI_REQUEST_NULL,
                        MPI_REQUEST_NULL};

  real* rows(int c, int y) const {
    return f->device_ptr(c) + static_cast<size_t>(y) * n.x;
  }
  // copy HALO rows of every component between the field and a buffer
  void copy(int y, real* b, bool toBuffer) const {
    size_t width = sizeof(real) * n.x * HALO, pitch = sizeof(real) * n.x * n.y;
    auto kind = aware ? cudaMemcpyDeviceToDevice
                      : (toBuffer ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice);
    for (int c = 0; c < f->ncomp(); c++) {
      real* r = rows(c, y);
      real* bc = b + c * block;
      if (toBuffer) {  // braces: checkCudaError is a block, so "if ...; else" fails
        checkCudaError(cudaMemcpy2DAsync(bc, width, r, pitch, width, n.z, kind,
                                         getCudaStream()));
      } else {
        checkCudaError(cudaMemcpy2DAsync(r, pitch, bc, width, width, n.z, kind,
                                         getCudaStream()));
      }
    }
  }
};

HaloExchange::HaloExchange() : impl_(std::make_unique<Impl>()) {}

HaloExchange::~HaloExchange() {
  // no checks: this can run at exit, after MPI or CUDA are shut down
  if (impl_->f && impl_->nccl) {
    distNcclSync();
  } else if (impl_->f) {
    int finalized;
    MPI_Finalized(&finalized);
    if (!finalized)
      MPI_Waitall(4, impl_->req, MPI_STATUSES_IGNORE);
  }
  if (impl_->unpacking)  // the buffers are freed next
    cudaStreamSynchronize(getCudaStream());
  if (impl_->done)
    cudaEventDestroy(impl_->done);
}

bool HaloExchange::active() const {
  return impl_->f != nullptr;
}

void HaloExchange::start(const Field& f) {
  finish();
  const System& s = *f.system();
  if (!s.isSplit())
    return;
  Impl& d = *impl_;
  DistTimer timer(distTimers().halo);
  d.f = &f;  // for copy(); back to nullptr if a step below throws
  struct Reset {
    const Field*& f;
    bool posted = false;
    ~Reset() {
      if (!posted)
        f = nullptr;
    }
  } reset{d.f};
  d.n = f.grid().size();  // local grid, halo rows included
  d.lo = s.haloLo();
  int hi = s.haloHi();
  d.owned = d.n.y - d.lo - hi;
  int P = distSize(), r = distRank();
  // the neighbour sends nothing (MPI_PROC_NULL) at an open edge
  d.up = hi > 0 ? (r + 1) % P : MPI_PROC_NULL;
  d.down = d.lo > 0 ? (r - 1 + P) % P : MPI_PROC_NULL;
  d.block = static_cast<size_t>(d.n.x) * HALO * d.n.z;
  size_t size = d.block * f.ncomp();
  // NCCL and CUDA-aware MPI send the rows from GPU buffers, else they go
  // through the host
  d.nccl = distNccl();
  bool aware = distCudaAware();  // read also with NCCL: a bad value is an error
  d.aware = d.nccl || aware;
  if (d.aware) {
    if (d.gpu.size() < 4 * size)
      d.gpu.allocate(4 * size);
  } else if (d.host.size() < 4 * size) {
    d.host.resize(4 * size);
  }
  real* b = d.aware ? d.gpu.get() : d.host.data();
  for (int k = 0; k < 4; k++)
    d.buf[k] = b + k * size;
  // top owned rows go up, into the low halo of the next rank;
  // bottom owned rows go down, into the high halo of the previous rank
  if (d.up != MPI_PROC_NULL)
    d.copy(d.lo + d.owned - HALO, d.buf[0], true);
  if (d.down != MPI_PROC_NULL)
    d.copy(d.lo, d.buf[1], true);
  if (d.nccl) {
    // no wait on the host: NCCL starts after the copies above. The unpack of
    // the last exchange is before them on the stream, so the receive buffers
    // are free.
    if (!d.done)
      checkCudaError(cudaEventCreateWithFlags(&d.done, cudaEventDisableTiming));
    size_t bytes = size * sizeof(real);
    std::vector<DistMessage> m;
    if (d.up != MPI_PROC_NULL && d.up == d.down) {
      // two ranks, periodic in y: one message each way. The buffers lie in a
      // row, so [send up, send down] lands in [from down, from up].
      m.push_back({false, d.buf[2], 2 * bytes, d.down});
      m.push_back({true, d.buf[0], 2 * bytes, d.up});
    } else {
      if (d.down != MPI_PROC_NULL)
        m.push_back({false, d.buf[2], bytes, d.down});
      if (d.up != MPI_PROC_NULL)
        m.push_back({false, d.buf[3], bytes, d.up});
      if (d.up != MPI_PROC_NULL)
        m.push_back({true, d.buf[0], bytes, d.up});
      if (d.down != MPI_PROC_NULL)
        m.push_back({true, d.buf[1], bytes, d.down});
    }
    distNcclPost(m, d.done);
    d.unpacking = false;
    reset.posted = true;
    return;
  }
  // MPI must see the packed rows, and the unpack of the last exchange must be done
  checkCudaError(cudaStreamSynchronize(getCudaStream()));
  d.unpacking = false;
  int count = static_cast<int>(size);
  check(MPI_Irecv(d.buf[2], count, MPI_REAL_T, d.down, 0, comm, &d.req[0]));
  check(MPI_Irecv(d.buf[3], count, MPI_REAL_T, d.up, 1, comm, &d.req[1]));
  check(MPI_Isend(d.buf[0], count, MPI_REAL_T, d.up, 0, comm, &d.req[2]));
  check(MPI_Isend(d.buf[1], count, MPI_REAL_T, d.down, 1, comm, &d.req[3]));
  reset.posted = true;
}

void HaloExchange::finish() {
  Impl& d = *impl_;
  if (!d.f)
    return;
  DistTimer timer(distTimers().halo);
  if (d.nccl)
    distNcclWait(d.done);
  else
    check(MPI_Waitall(4, d.req, MPI_STATUSES_IGNORE));
  // On the stream: later kernels see the halo rows. The next start() and the
  // destructor wait for these copies before the buffers are used again or freed.
  if (d.down != MPI_PROC_NULL)
    d.copy(0, d.buf[2], false);
  if (d.up != MPI_PROC_NULL)
    d.copy(d.lo + d.owned, d.buf[3], false);
  d.unpacking = true;
  d.f = nullptr;
}

void exchangeHalo(const Field& f) {
  if (!f.system()->isSplit())
    return;
  static HaloExchange h;  // keeps its page-locked buffers: they are slow to allocate
  h.start(f);
  h.finish();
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
                        displs.data(), rowType, 0, comm));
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
                        MPI_BYTE, MPI_BOR, comm));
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

    int code = MPI_File_open(comm, path.c_str(),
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
  check(MPI_Barrier(comm));  // the file is whole when any rank returns
}

#endif
