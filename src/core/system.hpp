#pragma once

#include "datatypes.hpp"
#include "gpubuffer.hpp"
#include "grid.hpp"
#include "world.hpp"

class CuSystem;

class System {
 public:
  /** Construct a system with a given grid which lives in a given world.
   *  With split in a distributed world, the system keeps only the rows of this
   *  MPI rank and HALO rows of each neighbour; geometry and regions are given
   *  for the whole grid. */
  System(const World* world,
         Grid grid,
         GpuBuffer<bool> geometry = GpuBuffer<bool>(),
         GpuBuffer<unsigned int> regions = GpuBuffer<unsigned int>(),
         bool split = false);

  // Systems should not be copied or moved
  System(const System&) = delete;
  System& operator=(const System&) = delete;
  System(System&&) = delete;
  System& operator=(System&&) = delete;

  /** Destroy the system. */
  virtual ~System() {}

  /** Return the world to which the system belongs. */
  const World* world() const;

  /** Return the grid of the system (of this rank, with halo rows, if split). */
  Grid grid() const;

  /** Return the grid of the whole system (equal to grid() if not split). */
  Grid globalGrid() const;

  /** True if the rows of the system are split over MPI ranks. */
  bool isSplit() const;
  /** Number of halo rows below and above the rows owned by this rank. */
  int haloLo() const;
  int haloHi() const;
  /** First owned row in the global grid. */
  int ownedStart() const;

  /** Return the cellsize of the world to which the system belongs. */
  real3 cellsize() const;

  /** Return the position of a cell of this system in the world. */
  real3 cellPosition(int3) const;

  /** Return the position of the origin of this system in the world. */
  real3 origin() const;

  /** Return the position of the center of this system in the world. */
  real3 center() const;

  /** Return the positions of the edges of this system in the world.
   *  {xmin, xmax, ymin, ymax, zmin, zmax} */
  std::array<real, 6> extent() const;

  /** Get the geometry of the system. */
  const GpuBuffer<bool>& geometry() const;

  /** Get the regions of the system. */
  const GpuBuffer<unsigned int>& regions() const;

  /** Check if a certain region index is defined. */
  void checkIdxInRegions(int idx) const;

  /** Return the number of cells which lie within the geometry (all ranks). */
  int cellsInGeo() const;

  /** Return a CuSystem which can be copied to the gpu and be used in cuda
   * kernels. */
  CuSystem cu() const;

 public:
  std::vector<unsigned int> uniqueRegions;

 private:
  const World* world_;
  Grid grid_;
  Grid globalGrid_;
  bool split_ = false;
  int haloLo_ = 0, haloHi_ = 0, ownedStart_ = 0;
  GpuBuffer<bool> geometry_;
  GpuBuffer<unsigned int> regions_;
  int cellsInGeo_;

  void splitRows();

  friend CuSystem;
};

struct CuSystem {
  explicit CuSystem(const System*);

  const Grid grid;
  const real3 cellsize;
  bool const* geometry = nullptr;
  unsigned int const* regions = nullptr;
  // local rows owned by this rank (all rows if not split): reductions skip halos
  const int ownedLo, ownedHi;

  __device__ bool owned(int idx) const;

  __device__ unsigned int getRegionIdx(int3 coo) const;
  __device__ unsigned int getRegionIdx(int idx) const;

  __device__ bool inGeometry(int3 coo) const;
  __device__ bool inGeometry(int idx) const;
  __device__ bool inRegion(unsigned int regionIdx, int3 coo) const;
  __device__ bool inRegion(unsigned int regionIdx, int idx) const;
  __device__ bool inSameRegion(unsigned int idx1, unsigned int idx2) const;
};

__device__ inline bool CuSystem::owned(int idx) const {
  int y = (idx / grid.size().x) % grid.size().y;
  return y >= ownedLo && y < ownedHi;
}

__device__ inline unsigned int CuSystem::getRegionIdx(int3 coo) const {
  if (!regions) {
    return 0;
  } else {
    return regions[grid.coord2index(coo)];
  }
}

__device__ inline unsigned int CuSystem::getRegionIdx(int idx) const {
  if (!regions) {
    return 0;
  } else {
    return regions[idx];
  }
}

__device__ inline bool CuSystem::inGeometry(int3 coo) const {
  return grid.cellInGrid(coo) && (!geometry || geometry[grid.coord2index(coo)]);
}

__device__ inline bool CuSystem::inGeometry(int idx) const {
  return grid.cellInGrid(idx) && (!geometry || geometry[idx]);
}

__device__ inline bool CuSystem::inRegion(unsigned int regionIdx, int3 coo) const {
  return grid.cellInGrid(coo) && (regionIdx == getRegionIdx(coo));
}

__device__ inline bool CuSystem::inRegion(unsigned int regionIdx, int idx) const {
  return grid.cellInGrid(idx) && (regionIdx == getRegionIdx(idx));
}

__device__ inline bool CuSystem::inSameRegion(unsigned int idx1,
                                              unsigned int idx2) const {
  return (getRegionIdx(idx1) == getRegionIdx(idx2));
}
