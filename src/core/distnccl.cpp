// GPU to GPU messages with NCCL, which uses NVLink and NVSwitch in a node and
// InfiniBand (GPUDirect RDMA) between nodes. NCCL is loaded at run time, so the
// build needs no NCCL: without it the messages go through MPI.

#ifdef MUMAX_MPI

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <mpi.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cudaerror.hpp"
#include "cudastream.hpp"
#include "dist.hpp"

namespace {

// The part of the NCCL API that is used, as in nccl.h (stable since NCCL 2.7).
using ncclResult_t = int;
using ncclComm_t = struct ncclComm*;
struct ncclUniqueId {
  char internal[128];
};
const int ncclInt8 = 0;

struct Nccl {
  const char* (*getErrorString)(ncclResult_t);
  ncclResult_t (*getVersion)(int*);
  ncclResult_t (*getUniqueId)(ncclUniqueId*);
  ncclResult_t (*commInitRank)(ncclComm_t*, int, ncclUniqueId, int);
  ncclResult_t (*groupStart)();
  ncclResult_t (*groupEnd)();
  ncclResult_t (*send)(const void*, size_t, int, int, ncclComm_t, cudaStream_t);
  ncclResult_t (*recv)(void*, size_t, int, int, ncclComm_t, cudaStream_t);
  ncclComm_t comm = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t queued = nullptr;  // the work before a post is queued
};

Nccl nccl;

void check(ncclResult_t result, const char* what) {
  if (result != 0)
    throw std::runtime_error(std::string("NCCL error in ") + what + ": " +
                             nccl.getErrorString(result));
}

void checkMpi(int code) {
  if (code != MPI_SUCCESS)
    throw std::runtime_error("MPI error " + std::to_string(code) + " at NCCL start");
}

// Loads libnccl.so.2: the one of the pip package nvidia-nccl-cu12 (the
// mumaxplus package preloads it), one in the library path, or the one of the
// conda or pixi environment. Returns false if it is not found.
bool load() {
  void* lib = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
  if (const char* prefix = std::getenv("CONDA_PREFIX"); !lib && prefix)
    lib = dlopen((std::string(prefix) + "/lib/libnccl.so.2").c_str(),
                 RTLD_NOW | RTLD_LOCAL);
  if (!lib)
    return false;
  auto sym = [&](auto& fn, const char* name) {
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
    return fn != nullptr;
  };
  return sym(nccl.getErrorString, "ncclGetErrorString") &&
         sym(nccl.getVersion, "ncclGetVersion") &&
         sym(nccl.getUniqueId, "ncclGetUniqueId") &&
         sym(nccl.commInitRank, "ncclCommInitRank") &&
         sym(nccl.groupStart, "ncclGroupStart") && sym(nccl.groupEnd, "ncclGroupEnd") &&
         sym(nccl.send, "ncclSend") && sym(nccl.recv, "ncclRecv");
}

// NCCL needs one GPU per rank: two ranks on one GPU make it fail. Compares
// the GPUs themselves, so one visible GPU per rank (CUDA_VISIBLE_DEVICES) is
// fine. Collective over the ranks of distComm() on this node.
bool ownGpu() {
  MPI_Comm node;
  checkMpi(MPI_Comm_split_type(distComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                               &node));
  int onNode;
  checkMpi(MPI_Comm_size(node, &onNode));
  char uuid[16] = {};
  int device;
  cudaDeviceProp prop;
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaGetDeviceProperties(&prop, device) == cudaSuccess)
    std::memcpy(uuid, prop.uuid.bytes, sizeof(uuid));
  std::vector<char> all(16 * static_cast<size_t>(onNode));
  checkMpi(MPI_Allgather(uuid, 16, MPI_BYTE, all.data(), 16, MPI_BYTE, node));
  checkMpi(MPI_Comm_free(&node));
  for (int a = 0; a < onNode; a++)
    for (int b = a + 1; b < onNode; b++)
      if (std::memcmp(&all[16 * a], &all[16 * b], 16) == 0)
        return false;
  return true;
}

// MIN (or MAX) of a flag over all ranks of distComm()
int agree(int flag, MPI_Op op) {
  int result;
  checkMpi(MPI_Allreduce(&flag, &result, 1, MPI_INT, op, distComm()));
  return result;
}

bool start() {
  std::string mode = "auto";
  if (const char* env = std::getenv("MUMAXPLUS_COMM"))
    mode = env;
  bool invalid = mode != "auto" && mode != "nccl" && mode != "mpi";
  // Every rank must take the same path, also if the environment differs
  // between nodes: all collective calls below run on every rank, and a rank
  // that asks for MPI makes all use MPI.
  bool loaded = mode != "mpi" && load();
  bool gpu = ownGpu();
  // a bad value on one rank stops all ranks, after the same collective calls
  if (agree(invalid, MPI_MAX))
    throw std::runtime_error("MUMAXPLUS_COMM should be auto, nccl or mpi on every rank");
  bool required = agree(mode == "nccl", MPI_MAX);
  int usable = agree(mode != "mpi" && loaded && gpu, MPI_MIN);
  std::string why = !loaded ? "libnccl.so.2 not found (pip install nvidia-nccl-cu12)"
                    : !gpu  ? "NCCL needs one GPU per MPI rank"
                            : "NCCL cannot be used on every rank";
  if (usable) {
    // a failure here falls back to MPI on all ranks (auto mode)
    std::string error;
    ncclUniqueId id{};
    try {
      if (distRank() == 0)
        check(nccl.getUniqueId(&id), "ncclGetUniqueId");
    } catch (const std::exception& e) {
      error = e.what();
    }
    if (agree(error.empty(), MPI_MIN)) {
      checkMpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, distComm()));
      try {
        check(nccl.commInitRank(&nccl.comm, distSize(), id, distRank()),
              "ncclCommInitRank");
        // shortcut: the communicator is not destroyed, process exit frees it
        checkCudaError(cudaStreamCreateWithFlags(&nccl.stream, cudaStreamNonBlocking));
        checkCudaError(cudaEventCreateWithFlags(&nccl.queued, cudaEventDisableTiming));
      } catch (const std::exception& e) {
        error = e.what();
      }
    }
    usable = agree(error.empty(), MPI_MIN);
    if (!usable)
      why = error.empty() ? "NCCL failed to start on another rank" : error;
  }
  if (!usable && required)
    throw std::runtime_error("MUMAXPLUS_COMM=nccl: " + why);
  return usable;
}

}  // namespace

bool distNccl() {
  // decided once: an error is not retried, so the ranks stay in step
  static int state = -1;
  if (state < 0) {
    state = 0;
    state = start();
  }
  return state == 1;
}

void distNcclPost(const std::vector<DistMessage>& messages, cudaEvent_t done) {
  checkCudaError(cudaEventRecord(nccl.queued, getCudaStream()));
  checkCudaError(cudaStreamWaitEvent(nccl.stream, nccl.queued, 0));
  check(nccl.groupStart(), "ncclGroupStart");
  for (const DistMessage& m : messages) {
    if (m.bytes == 0)
      continue;
    if (m.send)
      check(nccl.send(m.data, m.bytes, ncclInt8, m.peer, nccl.comm, nccl.stream),
            "ncclSend");
    else
      check(nccl.recv(m.data, m.bytes, ncclInt8, m.peer, nccl.comm, nccl.stream),
            "ncclRecv");
  }
  check(nccl.groupEnd(), "ncclGroupEnd");
  checkCudaError(cudaEventRecord(done, nccl.stream));
}

void distNcclWait(cudaEvent_t done) {
  checkCudaError(cudaStreamWaitEvent(getCudaStream(), done, 0));
}

void distNcclSync() {
  if (nccl.stream)
    cudaStreamSynchronize(nccl.stream);  // no throw: also called in destructors
}

#endif
