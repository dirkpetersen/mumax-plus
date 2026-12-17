// Check that each rank can compute its own rows of the demag kernel with the
// mumax-plus kernel code: StrayFieldKernel on a sub-grid (same x and z extent,
// y origin shifted by the first row of the rank) must give exactly the rows
// of the full kernel. Links the static libraries of a mumax-plus build.
//
// usage: kernelrows nx ny nz ranks [dx dy dz] [pbc]
//   source and destination sizes; pbc: periodic in x and y (image sum in the kernel)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "field.hpp"
#include "grid.hpp"
#include "strayfieldkernel.hpp"
#include "world.hpp"

int main(int argc, char** argv) {
  bool pbc = std::string(argv[argc - 1]) == "pbc";
  if (pbc)
    argc--;
  if (argc < 5) {
    std::fprintf(stderr, "usage: kernelrows nx ny nz ranks [dx dy dz] [pbc]\n");
    return 1;
  }
  int3 src{std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])};
  int P = std::atoi(argv[4]);
  int3 dst = argc > 7 ? int3{std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7])}
                      : src;
  real3 cellsize{1e-9, 1.3e-9, 0.7e-9};
  // pbc: a master grid that holds both magnets, 1 image in x and 2 in y
  Grid master(int3{2 * (src.x + dst.x) + 6, 3 * (src.y + dst.y), 0}, int3{-2, -4, 0});
  std::unique_ptr<World> worldPtr(pbc ? new World(cellsize, master, int3{1, 2, 0})
                                      : new World(cellsize));
  const World& world = *worldPtr;
  // the destination magnet sits beside the source, as for a stray field
  Grid srcGrid(src, int3{0, 0, 0}), dstGrid(dst, int3{src.x + 3, -2, 1});
  const int order = 11;
  const double eps = 5e-10, switchingRadius = -1;

  StrayFieldKernel full(dstGrid, srcGrid, &world, order, eps, switchingRadius);
  Grid kg = full.grid();
  int3 n = kg.size();
  std::vector<real> ref = full.field().getData();  // [c][z][y][x]

  double maxDiff = 0, maxRef = 0;
  for (int r = 0, y0 = 0; r < P; r++) {
    int rows = n.y / P + (r < n.y % P ? 1 : 0);
    if (rows > 0) {
      Grid sub(int3{n.x, rows, n.z}, kg.origin() + int3{0, y0, 0});
      StrayFieldKernel part(sub, &world, order, eps, switchingRadius);
      std::vector<real> got = part.field().getData();
      for (int c = 0; c < 6; c++)
        for (int z = 0; z < n.z; z++)
          for (int y = 0; y < rows; y++)
            for (int x = 0; x < n.x; x++) {
              real a = got[((static_cast<long>(c) * n.z + z) * rows + y) * n.x + x];
              real b = ref[((static_cast<long>(c) * n.z + z) * n.y + y0 + y) * n.x + x];
              double d = std::fabs(static_cast<double>(a) - b);
              if (!(d <= maxDiff))  // NaN stays as infinity
                maxDiff = std::isnan(d) ? INFINITY : d;
              maxRef = std::fmax(maxRef, std::fabs(b));
            }
    }
    y0 += rows;
  }
  bool ok = maxDiff == 0 && maxRef > 0;
  std::printf("src %dx%dx%d, dst %dx%dx%d, kernel grid %dx%dx%d, %d ranks%s: max diff %.2e, "
              "max |K| %.2e %s\n",
              src.x, src.y, src.z, dst.x, dst.y, dst.z, n.x, n.y, n.z, P, pbc ? ", pbc" : "",
              maxDiff, maxRef,
              ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
