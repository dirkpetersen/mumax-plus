#include <pybind11/numpy.h>

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "dist.hpp"
#include "field.hpp"
#include "system.hpp"
#include "wrappers.hpp"

#ifdef _MSC_VER  // On Windows, ssize_t is undefined, so declare it manually
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif

void wrap_field(py::module& m) {
  py::class_<Field>(m, "Field")
      .def_property_readonly("grid",
                             [](const Field* f) { return f->system()->globalGrid(); })
      .def_property_readonly("ncomp", &Field::ncomp)
      .def("get", [](const Field* f) { return fieldToArray(*f); })
      .def("set", [](Field* f, py::array_t<real> data) { setArrayInField(*f, data); });
}

void setArrayInField(Field& f, py::array_t<real> input) {
  // The data is read as one C-ordered block, so copy strided arrays (slices,
  // transposes) into that order first.
  py::array_t<real, py::array::c_style | py::array::forcecast> data(input);
  ssize_t ndim = data.ndim();

  if (ndim == 1) {
    if (data.shape(0) != f.ncomp()) {
      std::stringstream ss;
      ss << "The number of components do not match, " << "expected " << data.shape(0)
         << ", got " << f.ncomp() << ".";
      throw std::invalid_argument(ss.str());
    }
    py::buffer_info buf = data.request();
    real* cValues = reinterpret_cast<real*>(buf.ptr);

    size_t nCells = f.grid().ncells();

    std::vector<real> buffer(nCells * f.ncomp());

    for (int c = 0; c < f.ncomp(); c++)
      std::fill_n(buffer.begin() + c * nCells, nCells, cValues[c]);

    f.setData(buffer.data());
  } else if (ndim == 4) {
    // the data covers the whole grid, also when the field is split over ranks
    const System& s = *f.system();
    int3 n = s.globalGrid().size();
    std::vector<int> shape{f.ncomp(), n.z, n.y, n.x};

    for (ssize_t i = 0; i < ndim; i++) {
      if (shape[i] != data.shape(i)) {
        std::stringstream ss;
        ss << "The shape of the data does not match the shape of the field, "
           << "expected (" << shape[0] << ", " << shape[1] << ", " << shape[2] << ", "
           << shape[3] << "), got (" << data.shape(0) << ", " << data.shape(1) << ", "
           << data.shape(2) << ", " << data.shape(3) << ").";
        throw std::invalid_argument(ss.str());
      }
    }
    py::buffer_info buf = data.request();
    if (s.isSplit()) {
      std::vector<real> local(static_cast<size_t>(f.grid().ncells()) * f.ncomp());
      sliceRows(buf.ptr, local.data(), sizeof(real), f.ncomp(), n,
                s.ownedStart() - s.haloLo(), f.grid().size().y);
      f.setData(local.data());
    } else {
      f.setData(reinterpret_cast<real*>(buf.ptr));
    }

  } else {
    throw std::invalid_argument(
        "The shape of the data does not match the shape of the field");
  }
}
