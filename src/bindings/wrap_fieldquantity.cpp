#include <memory>

#include "cudaerror.hpp"
#include "cudastream.hpp"
#include "dist.hpp"
#include "field.hpp"
#include "fieldquantity.hpp"
#include "quantityevaluator.hpp"
#include "system.hpp"
#include "wrappers.hpp"

void wrap_fieldquantity(py::module& m) {
  py::class_<FieldQuantity>(m, "FieldQuantity")
      .def_property_readonly("name", &FieldQuantity::name)
      .def_property_readonly("unit", &FieldQuantity::unit)
      .def_property_readonly("ncomp", &FieldQuantity::ncomp)
      .def_property_readonly("grid",
                             [](const FieldQuantity* q) {
                               auto s = q->system();
                               return s && s->isSplit() ? s->globalGrid() : q->grid();
                             })
      .def_property_readonly("system", &FieldQuantity::system)
      .def(
          "eval",
          [](const FieldQuantity* q, bool rank0Only) -> py::object {
            auto s = q->system();
            auto array = fieldToArray(q->eval(), rank0Only);
            if (rank0Only && s && s->isSplit() && distRank() != 0)
              return py::none();
            return array;
          },
          py::arg("rank0_only") = false)
      .def("write_ovf_rows",
           [](const FieldQuantity* q, const std::string& path, py::bytes header,
              py::bytes footer) { writeOvfRows(q->eval(), path, header, footer); })
      // exec does the same as eval but without returning the result (useful for
      // benchmarking)
      .def("exec",
           [](const FieldQuantity* q) {
             q->eval();
             checkCudaError(cudaStreamSynchronize(getCudaStream()));
           })
      .def("average", &FieldQuantity::average)
      .def("get_rgb", &FieldQuantity::getRGB);
}

void wrap_magnetfieldquantity(py::module& m) {
  py::class_<M_FieldQuantity, FieldQuantity>(m, "MagnetFieldQuantity");
}

void wrap_ferromagnetfieldquantity(py::module& m) {
  py::class_<FM_FieldQuantity, FieldQuantity>(m, "FerromagnetFieldQuantity");
}

void wrap_antiferromagnetfieldquantity(py::module& m) {
  py::class_<AFM_FieldQuantity, FieldQuantity>(m, "AntiferromagnetFieldQuantity");
}

void wrap_altermagnetfieldquantity(py::module& m) {
  py::class_<ATM_FieldQuantity, FieldQuantity>(m, "AltermagnetFieldQuantity");
}

void wrap_ncafmfieldquantity(py::module& m) {
  py::class_<NcAfm_FieldQuantity, FieldQuantity>(m, "NcAfmFieldQuantity");
}
