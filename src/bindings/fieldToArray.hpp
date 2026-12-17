#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <type_traits>

#include "field.hpp"

namespace py = pybind11;

template <typename T = real>
py::array_t<T> fieldToArray(const Field& f) {
  size_t n = static_cast<size_t>(f.grid().ncells()) * f.ncomp();
  real* fieldData = new real[n];
  f.getData(fieldData);

  // Cast FieldData to type T if not real
  T* data;
  if (std::is_same<T, real>::value) {
    data = reinterpret_cast<T*>(fieldData);
  } else {
    data = new T[n];
    for (size_t i = 0; i < n; ++i) {
      data[i] = static_cast<T>(fieldData[i]);
    }
    delete[] fieldData;
  }

  // Create a Python object that will free the allocated
  // memory when destroyed
  // TODO: figure out how this works
  // https://stackoverflow.com/questions/44659924/returning-numpy-arrays-via-pybind11
  py::capsule free_when_done(data, [](void* p) {
    T* data = reinterpret_cast<T*>(p);
    delete[] data;
  });

  // py::ssize_t: the byte stride of a component overflows int above 2^31 bytes
  py::ssize_t shape[4] = {f.ncomp(), f.grid().size().z, f.grid().size().y,
                          f.grid().size().x};

  py::ssize_t strides[4];
  strides[0] = sizeof(T) * shape[3] * shape[2] * shape[1];
  strides[1] = sizeof(T) * shape[3] * shape[2];
  strides[2] = sizeof(T) * shape[3];
  strides[3] = sizeof(T);

  return py::array_t<T>(shape, strides, data, free_when_done);
}
