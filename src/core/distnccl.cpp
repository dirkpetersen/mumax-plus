// GPU to GPU messages with NCCL, which uses NVLink and NVSwitch in a node and
// InfiniBand (GPUDirect RDMA) between nodes. NCCL is loaded at run time, so the
// build needs no NCCL: without it the messages go through MPI.

#ifdef MUMAX_MPI

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <mpi.h>

#include <cstdlib>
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

// Loads libnccl.so.2 (the mumaxplus package preloads the one of the pip package
// nvidia-nccl-cu12 if it is installed). Returns false if it is not found.
bool load() {
  void* lib = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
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

// NCCL needs one GPU per rank: two ranks on one GPU make it fail.
bool ownGpu() {
  MPI_Comm node;
  checkMpi(MPI_Comm_split_type(distComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                               &node));
  int onNode;
  checkMpi(MPI_Comm_size(node, &onNode));
  checkMpi(MPI_Comm_free(&node));
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && onNode <= count;
}

bool start() {
  std::string mode = "auto";
  if (const char* env = std::getenv("MUMAXPLUS_COMM"))
    mode = env;
  if (mode != "auto" && mode != "nccl" && mode != "mpi")
    throw std::runtime_error("MUMAXPLUS_COMM should be auto, nccl or mpi, not '" +
                             mode + "'");
  if (mode == "mpi")
    return false;
  bool loaded = load();
  bool gpu = ownGpu();
  // every rank must take the same path
  int ok = loaded && gpu, all;
  checkMpi(MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, distComm()));
  if (!all) {
    if (mode == "nccl")
      throw std::runtime_error(
          !loaded ? "MUMAXPLUS_COMM=nccl: libnccl.so.2 not found (pip install "
                    "nvidia-nccl-cu12)"
          : !gpu  ? "MUMAXPLUS_COMM=nccl: NCCL needs one GPU per MPI rank"
                  : "MUMAXPLUS_COMM=nccl: NCCL is not usable on every rank");
    return false;
  }
  ncclUniqueId id;
  if (distRank() == 0)
    check(nccl.getUniqueId(&id), "ncclGetUniqueId");
  checkMpi(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, distComm()));
  check(nccl.commInitRank(&nccl.comm, distSize(), id, distRank()), "ncclCommInitRank");
  // shortcut: the communicator is not destroyed, the process exit frees it
  checkCudaError(cudaStreamCreateWithFlags(&nccl.stream, cudaStreamNonBlocking));
  checkCudaError(cudaEventCreateWithFlags(&nccl.queued, cudaEventDisableTiming));
  return true;
}

}  // namespace

bool distNccl() {
  static const bool on = start();
  return on;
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
