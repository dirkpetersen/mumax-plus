#include "system.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "datatypes.hpp"
#include "dist.hpp"
#include "gpubuffer.hpp"
#include "grid.hpp"
#include "reduce.hpp"
#include "world.hpp"

System::System(const World* world,
               Grid grid,
               GpuBuffer<bool> geometry,
               GpuBuffer<unsigned int> regions,
               bool split)
    : grid_(grid),
      globalGrid_(grid),
      world_(world),
      geometry_(std::move(geometry)),
      regions_(std::move(regions)) {
  // shortcut: cell indices are 32-bit int, upgrade to 64-bit indices for
  // systems (also padded demag grids) of 2^31 cells or more. Checked in two
  // steps so that the product itself cannot overflow.
  long long nxy = static_cast<long long>(grid.size().x) * grid.size().y;
  if (nxy > INT_MAX || nxy * grid.size().z > INT_MAX) {
    throw std::invalid_argument(
        "The grid has too many cells: the number of cells (including the padded "
        "grid of the demag calculation) must be smaller than 2^31");
  }
  if (geometry_.size() != 0 && geometry_.size() != grid_.ncells()) {
    throw std::runtime_error(
        "The size of the geometry buffer does not match the size of the "
        "system.");
  }
  if (regions_.size() != 0 && regions_.size() != grid_.ncells()) {
    throw std::runtime_error(
        "The size of the region buffer does not match the size of the "
        "system.");
  }
  if (regions_.size() != 0) {
    // Filter out unique region indices
    std::vector<unsigned int> regionsVec = regions_.getData();
    std::set<unsigned int> uni(regionsVec.begin(),
                               regionsVec.end());  // The order is of no importance
    uniqueRegions = std::vector<unsigned int>(uni.begin(), uni.end());
  }
  if (geometry_.size() != 0) {
    std::vector<bool> v = geometry_.getData();
    cellsInGeo_ = grid_.ncells() - std::count(v.begin(), v.end(), false);
  } else {
    cellsInGeo_ = grid_.ncells();
  }
  if (split && world->distributed())
    splitRows();
}

void System::splitRows() {
  int P = distSize(), r = distRank();
  int3 n = globalGrid_.size();
  if (n.y / P < HALO)
    throw std::invalid_argument("A distributed magnet needs at least " +
                                std::to_string(HALO) + " rows (y) per MPI rank");
  // periodic in y only if the magnet spans the mastergrid in y
  bool periodic = world_->mastergrid().size().y == n.y;
  int y0 = splitStart(n.y, P, r), owned = splitCount(n.y, P, r);
  haloLo_ = (r > 0 || periodic) ? HALO : 0;
  haloHi_ = (r < P - 1 || periodic) ? HALO : 0;
  ownedStart_ = y0;
  int nyLocal = haloLo_ + owned + haloHi_;
  grid_ =
      Grid(int3{n.x, nyLocal, n.z}, globalGrid_.origin() + int3{0, y0 - haloLo_, 0});
  if (geometry_.size() != 0) {
    std::vector<bool> g = geometry_.getData();  // packed: copy to plain bools
    std::unique_ptr<bool[]> global(new bool[g.size()]), local(new bool[grid_.ncells()]);
    std::copy(g.begin(), g.end(), global.get());
    sliceRows(global.get(), local.get(), sizeof(bool), 1, n, y0 - haloLo_, nyLocal);
    geometry_ = GpuBuffer<bool>(grid_.ncells(), local.get());
  }
  if (regions_.size() != 0) {
    std::vector<unsigned int> global = regions_.getData(), local(grid_.ncells());
    sliceRows(global.data(), local.data(), sizeof(unsigned int), 1, n, y0 - haloLo_,
              nyLocal);
    regions_ = GpuBuffer<unsigned int>(local);
  }
  split_ = true;
}

const World* System::world() const {
  return world_;
}

Grid System::grid() const {
  return grid_;
}

Grid System::globalGrid() const {
  return globalGrid_;
}

bool System::isSplit() const {
  return split_;
}

int System::haloLo() const {
  return haloLo_;
}

int System::haloHi() const {
  return haloHi_;
}

int System::ownedStart() const {
  return ownedStart_;
}

real3 System::cellsize() const {
  return world()->cellsize();
}

real3 System::cellPosition(int3 idx) const {
  int3 p = grid().origin() + idx;
  real3 c = cellsize();
  return real3{p.x * c.x, p.y * c.y, p.z * c.z};
}

real3 System::origin() const {
  // of the whole system, also when split
  return cellPosition(globalGrid_.origin() - grid_.origin());
}

real3 System::center() const {
  int3 size = globalGrid_.size();
  real3 corner1 = origin();
  real3 corner2 =
      cellPosition(globalGrid_.origin() - grid_.origin() + size - int3{1, 1, 1});
  return (corner2 + corner1) / 2;
}

std::array<real, 6> System::extent() const {
  real3 minEdge = origin() - 0.5 * cellsize();
  real3 maxEdge = minEdge + int3_to_real3(globalGrid_.size()) * cellsize();
  return {minEdge.x, maxEdge.x, minEdge.y, maxEdge.y, minEdge.z, maxEdge.z};
}

const GpuBuffer<bool>& System::geometry() const {
  return geometry_;
}

const GpuBuffer<unsigned int>& System::regions() const {
  return regions_;
}

void System::checkIdxInRegions(int idx) const {
  if (!idxInRegions(GpuBuffer<unsigned int>(uniqueRegions), idx)) {
    throw std::invalid_argument("The region index " + std::to_string(idx) +
                                " is not defined.");
  }
}

int System::cellsInGeo() const {
  return cellsInGeo_;
}

CuSystem System::cu() const {
  return CuSystem(this);
}

CuSystem::CuSystem(const System* system)
    : grid(system->grid()),
      cellsize(system->cellsize()),
      geometry(system->geometry_.get()),
      regions(system->regions_.get()),
      ownedLo(system->haloLo_),
      ownedHi(system->grid_.size().y - system->haloHi_) {}
