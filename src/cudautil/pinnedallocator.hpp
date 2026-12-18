#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <new>
#include <vector>

/** Allocator of page-locked host memory, for std::vector buffers that are
 *  copied to and from the GPU often: such copies run about twice as fast as
 *  from pageable memory, and MPI can send them without an extra copy. */
template <class T>
struct PinnedAllocator {
  using value_type = T;
  PinnedAllocator() = default;
  template <class U>
  PinnedAllocator(const PinnedAllocator<U>&) {}

  T* allocate(std::size_t n) {
    void* p = nullptr;
    if (cudaMallocHost(&p, n * sizeof(T)) != cudaSuccess)
      throw std::bad_alloc();
    return static_cast<T*>(p);
  }
  // not checked: at program exit the CUDA context can be gone already
  void deallocate(T* p, std::size_t) { cudaFreeHost(p); }
};

template <class T, class U>
bool operator==(const PinnedAllocator<T>&, const PinnedAllocator<U>&) {
  return true;
}
template <class T, class U>
bool operator!=(const PinnedAllocator<T>&, const PinnedAllocator<U>&) {
  return false;
}

template <class T>
using PinnedVector = std::vector<T, PinnedAllocator<T>>;
