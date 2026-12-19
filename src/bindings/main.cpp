#include "dist.hpp"
#include "gpumemorypool.hpp"
#include "wrappers.hpp"

PYBIND11_MODULE(MUMAX_MODULE_NAME, m) {
  m.attr("FP_PRECISION") = FP_PRECISION;
#ifdef MUMAX_MPI
  m.attr("MPI") = true;
#else
  m.attr("MPI") = false;
#endif
  m.def("mpi_rank", &distRank, "rank of this process in a distributed run (0 if not)");
  m.def("mpi_size", &distSize, "number of processes in a distributed run (1 if not)");
  m.def("mpi_split", &distSplit, py::arg("groups"),
        "split the processes into groups, one simulation each; returns the group");
  m.def("mpi_abort", &distAbort, py::arg("code"), "stop all processes of the run");
  m.def(
      "gpu_memory_pool",
      [] { return std::make_pair(memoryPool.allocated(), memoryPool.peak()); },
      "bytes of GPU memory that the memory pool holds now, and the peak");
  m.def("mpi_cuda_aware", &distCudaAware, "true if MPI sends GPU memory directly");
#ifdef MUMAX_MPI
  m.def(
      "mpi_nccl", [] { return distSize() > 1 && distNccl(); },
      "true if NCCL moves the GPU data of a distributed run (NVLink, NVSwitch, "
      "InfiniBand); collective the first time");
#else
  m.def("mpi_nccl", [] { return false; }, "true if NCCL moves the GPU data");
#endif
  m.def(
      "dist_timers",
      [](bool reset) {
        DistTimers t = distTimers();
        if (reset)
          distTimers() = DistTimers();
        return py::dict(py::arg("halo") = t.halo, py::arg("demag") = t.demag,
                        py::arg("alltoall") = t.alltoall);
      },
      py::arg("reset") = false,
      "seconds in the halo exchange, demag and its all-to-all on this rank "
      "(counted only if MUMAXPLUS_DIST_TIMERS=1)");
  wrap_fieldquantity(m);
  wrap_altermagnetfieldquantity(m);
  wrap_antiferromagnetfieldquantity(m);
  wrap_ferromagnetfieldquantity(m);
  wrap_ncafmfieldquantity(m);
  wrap_magnetfieldquantity(m);
  wrap_scalarquantity(m);
  wrap_altermagnetscalarquantity(m);
  wrap_antiferromagnetscalarquantity(m);
  wrap_ferromagnetscalarquantity(m);
  wrap_ncafmscalarquantity(m);
  wrap_magnetscalarquantity(m);
  wrap_magnet(m);
  wrap_mfm(m);
  wrap_altermagnet(m);
  wrap_antiferromagnet(m);
  wrap_ferromagnet(m);
  wrap_ncafm(m);
  wrap_field(m);
  wrap_grid(m);
  wrap_parameter(m);
  wrap_timesolver(m);
  wrap_variable(m);
  wrap_world(m);
  wrap_poissonsolver(m);
  wrap_linsolver(m);
  wrap_strayfield(m);
  wrap_system(m);
  wrap_dmitensor(m);
  wrap_voronoi(m);
  wrap_window(m);
  wrap_traction(m);
}
