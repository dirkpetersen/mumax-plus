#include <memory>

#include "dist.hpp"
#include "field.hpp"
#include "fieldquantity.hpp"
#include "variable.hpp"
#include "wrappers.hpp"

void wrap_variable(py::module& m) {
  py::class_<Variable, FieldQuantity>(m, "Variable")
      .def(
          "get",
          [](const Variable* v, bool rank0Only) -> py::object {
            auto array = fieldToArray(v->field(), rank0Only);
            if (rank0Only && v->system()->isSplit() && distRank() != 0)
              return py::none();
            return array;
          },
          py::arg("rank0_only") = false)
      .def("set",
           [](const Variable* v, py::array_t<real> data) {
             Field tmp(v->system(), v->ncomp());
             setArrayInField(tmp, data);
             v->set(std::move(tmp));
           })
      .def("set_in_region", [](const Variable* v, unsigned int idx,
                               real value) { v->setInRegion(idx, value); })
      .def("set_in_region", [](const Variable* v, unsigned int idx, real3 value) {
        v->setInRegion(idx, value);
      });
}
