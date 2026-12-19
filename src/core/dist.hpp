#pragma once

// Distribution of a system over MPI ranks. The grid is split along y in rows:
// rank r owns rows [splitStart, splitStart + splitCount) of the global grid,
// and its local grid adds HALO copied rows on each side that has a neighbour.
// Without MUMAX_MPI (the default build) there is one rank and no MPI call.

#ifdef MUMAX_MPI
#include <cuda_runtime.h>
#include <mpi.h>
#endif

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "datatypes.hpp"
#include "grid.hpp"

class Field;

// Rows copied from each neighbour: covers stencils of +-2 cells in y.
constexpr int HALO = 2;

/** Start MPI if it is not started yet (MPI_Finalize then runs at exit).
 *  @throws std::runtime_error in a build without MPI under an MPI launcher. */
void distInit();
int distRank();  // rank in the group of this process (see distSplit)
int distSize();  // processes in the group of this process

/** Split the MPI processes into `groups` groups of equal size, each a separate
 *  simulation: consecutive ranks form a group. Call it once, before the first
 *  distributed World. Returns the group index of this process.
 *  @throws std::invalid_argument if the process count is not a multiple. */
int distSplit(int groups);
#ifdef MUMAX_MPI
MPI_Comm distComm();  // the processes of one simulation (MPI_COMM_WORLD if not split)

/** True if NCCL carries the GPU data of the halo exchange and the demag
 *  all-to-all: over NVLink and NVSwitch in a node, InfiniBand between nodes.
 *  Needs libnccl.so.2 and one GPU per rank. MUMAXPLUS_COMM=mpi turns it off,
 *  MUMAXPLUS_COMM=nccl makes it required. Collective at the first call. */
bool distNccl();
/** One message of distNcclPost: GPU memory, to or from a rank of distComm(). */
struct DistMessage {
  bool send;
  void* data;
  size_t bytes;
  int peer;
};
/** Posts the messages on the NCCL stream after the work queued so far on the
 *  stream of mumax+, then records `done`. Every rank must post matching
 *  messages in the same order. */
void distNcclPost(const std::vector<DistMessage>& messages, cudaEvent_t done);
/** Work queued after this on the stream of mumax+ waits for `done`. */
void distNcclWait(cudaEvent_t done);
/** Waits on the host for all posted messages (for destructors: no throw). */
void distNcclSync();
#endif
/** Stop all ranks, so that an error on one rank does not hang the others. */
void distAbort(int code);

int splitStart(int n, int P, int r);
int splitCount(int n, int P, int r);

/** True if MPI can send and receive GPU memory (CUDA-aware MPI). The
 *  environment variable MUMAXPLUS_CUDA_AWARE=0 or 1 overrides the check of the
 *  MPI library (Open MPI only; for other MPI libraries set it). */
bool distCudaAware();

/** Seconds this rank spent in the halo exchange, in the distributed demag, and
 *  in the all-to-all of the demag. Counted only if MUMAXPLUS_DIST_TIMERS=1:
 *  each timed part then waits for the GPU at its start and end. */
struct DistTimers {
  double halo = 0, demag = 0, alltoall = 0;
};
DistTimers& distTimers();
bool distTiming();
double distClock();  // seconds, after the GPU is done

/** Adds the time from construction to destruction to `total` if timing is on. */
class DistTimer {
 public:
  explicit DistTimer(double& total) : total_(distTiming() ? &total : nullptr) {
    if (total_)
      start_ = distClock();
  }
  ~DistTimer() {
    if (total_)
      *total_ += distClock() - start_;
  }

 private:
  double* total_;
  double start_ = 0;
};

/** The value of rank 0 on every rank (for settings that all ranks must share). */
int distBcastInt(int value);

/** Global maximum and sum of one value per rank. */
real distMax(real value);
real distSum(real value);

/** Copy the owned rows next to the halo rows of the neighbours of every
 *  component of a field of a split system. No-op for an unsplit system. */
void exchangeHalo(const Field&);

/** A halo exchange in two parts, so that work that does not read the halo rows
 *  can run while the rows are in transit: start() packs the rows and posts the
 *  messages, finish() waits and writes the halo rows. Keeps its buffers for the
 *  next exchange. Both are no-ops for an unsplit system. */
class HaloExchange {
 public:
  HaloExchange();
  ~HaloExchange();  // waits for messages in transit, does not write the field
  HaloExchange(const HaloExchange&) = delete;
  HaloExchange& operator=(const HaloExchange&) = delete;
  /** Finishes an exchange in transit, then starts one for f. f must stay
   *  alive and its owned rows unchanged until finish(). */
  void start(const Field& f);
  void finish();
  bool active() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Copy rows [y0, y0 + nyLocal) of a global [ncomp][z][y][x] array to a local
 *  array (rows taken modulo ny, for periodic halos). */
void sliceRows(const void* global,
               void* local,
               size_t elemSize,
               int ncomp,
               int3 globalSize,
               int y0,
               int nyLocal);

/** Inverse of sliceRows for the owned rows [haloLo, haloLo + nOwned) of every
 *  rank: every rank gets the whole global array (zero where no rank owns). With
 *  toAll false only rank 0 gets it, and global is not used on the other ranks. */
void gatherRows(const void* local,
                void* global,
                size_t elemSize,
                int ncomp,
                int3 globalSize,
                int y0Owned,
                int haloLo,
                int nOwned,
                int nyLocal,
                bool toAll = true);

/** Write a field of a split system to one OVF 2.0 "Binary 4" file with MPI-IO:
 *  the header (it ends with the 4-byte control number), the values as float32 in
 *  (z, y, x, component) order, then the footer. Every rank writes its own rows.
 *  Collective: every rank calls it with the same arguments. */
void writeOvfRows(const Field& f,
                  const std::string& path,
                  const std::string& header,
                  const std::string& footer);
