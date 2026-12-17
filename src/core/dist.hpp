#pragma once

// Distribution of a system over MPI ranks. The grid is split along y in rows:
// rank r owns rows [splitStart, splitStart + splitCount) of the global grid,
// and its local grid adds HALO copied rows on each side that has a neighbour.
// Without MUMAX_MPI (the default build) there is one rank and no MPI call.

#include <cstddef>

#include "datatypes.hpp"
#include "grid.hpp"

class Field;

// Rows copied from each neighbour: covers stencils of +-2 cells in y.
constexpr int HALO = 2;

/** Start MPI if it is not started yet (MPI_Finalize then runs at exit).
 *  @throws std::runtime_error in a build without MPI under an MPI launcher. */
void distInit();
int distRank();
int distSize();
/** Stop all ranks, so that an error on one rank does not hang the others. */
void distAbort(int code);

int splitStart(int n, int P, int r);
int splitCount(int n, int P, int r);

/** Global maximum and sum of one value per rank. */
real distMax(real value);
real distSum(real value);

/** Copy the owned rows next to the halo rows of the neighbours of every
 *  component of a field of a split system. No-op for an unsplit system. */
void exchangeHalo(const Field&);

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
 *  rank: every rank gets the whole global array (zero where no rank owns). */
void gatherRows(const void* local,
                void* global,
                size_t elemSize,
                int ncomp,
                int3 globalSize,
                int y0Owned,
                int haloLo,
                int nOwned,
                int nyLocal);
