#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <stdexcept>

#include "cudaerror.hpp"
#include "cudalaunch.hpp"
#include "cudastream.hpp"
#include "datatypes.hpp"
#include "dist.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "gpumemorypool.hpp"
#include "reduce.hpp"

// Reductions over all cells with thrust: they use the whole GPU, the old kernels
// used one block of 256 threads.
namespace {

// Gives thrust its temporary storage from the mumax+ memory pool.
struct PoolAllocator {
  typedef char value_type;
  char* allocate(std::ptrdiff_t n) {
    return static_cast<char*>(memoryPool.allocate(static_cast<size_t>(n)));
  }
  void deallocate(char* p, size_t) {
    void* ptr = p;
    memoryPool.recycle(&ptr);
  }
};

template <typename CellValue, typename Op>
real reduceCells(int ncells, CellValue cellValue, real init, Op op) {
  PoolAllocator alloc;
  return thrust::transform_reduce(thrust::cuda::par(alloc).on(getCudaStream()),
                                  thrust::counting_iterator<int>(0),
                                  thrust::counting_iterator<int>(ncells),
                                  cellValue, init, op);
}

// fmax ignores NaN, as the old kernels did. thrust::maximum does not.
struct Max {
  __device__ real operator()(real a, real b) const { return fmax(a, b); }
};

// Own functor: thrust::plus is deprecated in CUDA 13.
struct Sum {
  __device__ real operator()(real a, real b) const { return a + b; }
};

struct MaxAbsValue {
  CuField f;
  __device__ real operator()(int i) const {
    real result = 0;
    if (f.cellInGeometry(i) && f.system.owned(i))
      for (int c = 0; c < f.ncomp; c++)
        result = fmax(result, abs(f.valueAt(i, c)));
    return result;
  }
};

struct VecNorm {
  CuField f;
  __device__ real operator()(int i) const {
    return f.cellInGeometry(i) && f.system.owned(i) ? norm(f.vectorAt(i)) : real(0);
  }
};

struct ComponentValue {
  CuField f;
  int comp;
  __device__ real operator()(int i) const {
    return f.cellInGeometry(i) && f.system.owned(i) ? f.valueAt(i, comp) : real(0);
  }
};

struct DotProduct {
  CuField f, g;
  __device__ real operator()(int i) const {
    real result = 0;
    if (f.cellInGeometry(i) && f.system.owned(i))
      for (int c = 0; c < f.ncomp; c++)
        result += f.valueAt(i, c) * g.valueAt(i, c);
    return result;
  }
};

}  // namespace

// Over all ranks if the system is split. Every rank must call these together.
static real overRanks(const Field& f, real value, bool max) {
  if (!f.system()->isSplit())
    return value;
  return max ? distMax(value) : distSum(value);
}

real maxAbsValue(const Field& f) {
  return overRanks(f, reduceCells(f.grid().ncells(), MaxAbsValue{f.cu()}, real(0), Max()),
                   true);
}

real maxVecNorm(const Field& f) {
  if (f.ncomp() != 3) {
    throw std::runtime_error("the input field of maxVecNorm should have 3 components");
  }
  return overRanks(f, reduceCells(f.grid().ncells(), VecNorm{f.cu()}, real(0), Max()),
                   true);
}

real fieldComponentAverage(const Field& f, int comp) {
  if (comp >= f.ncomp()) {
    throw std::runtime_error("Can not take the average of component " +
                             std::to_string(comp) + " of a field which has only " +
                             std::to_string(f.ncomp()) + " components");
  }
  int cellsingeo = f.system()->cellsInGeo();
  return overRanks(f,
                   reduceCells(f.grid().ncells(), ComponentValue{f.cu(), comp}, real(0),
                               Sum()),
                   false) /
         cellsingeo;
}

std::vector<real> fieldAverage(const Field& f) {
  std::vector<real> result;
  for (int c = 0; c < f.ncomp(); c++)
    result.push_back(fieldComponentAverage(f, c));
  return result;
}

real dotSum(const Field& f, const Field& g) {
  if (f.system() != g.system())
    throw std::invalid_argument(
        "Can not take the dot sum of the two fields because they are not "
        "defined on the same system.");

  return overRanks(
      f, reduceCells(f.grid().ncells(), DotProduct{f.cu(), g.cu()}, real(0), Sum()), false);
}

__global__ void k_idxInRegions(bool* result,
                               unsigned int* regions,
                               size_t size,
                               unsigned int ridx) {
  __shared__ bool sdata[BLOCKDIM];
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int thread_id = threadIdx.x;

  bool found = false;

  for (int i = tid; i < size; i += blockDim.x * gridDim.x) {
    if (regions[i] == ridx) {
      found = true;
      break;
    }
  }

  sdata[thread_id] = found;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (thread_id < s)
      sdata[thread_id] = sdata[thread_id] || sdata[thread_id + s];
    __syncthreads();
  }

  // Set the result
  if (thread_id == 0)
    *result = sdata[0];
}

bool idxInRegions(GpuBuffer<unsigned int> regions, unsigned int idx) {
  GpuBuffer<bool> d_result(1);
  cudaLaunchReductionKernel(k_idxInRegions, d_result.get(), regions.get(),
                            regions.size(), idx);

  // copy the result to the host and return
  bool result;
  checkCudaError(cudaMemcpyAsync(&result, d_result.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}

__global__ void k_isUniformComponent(bool* isUniform, CuField f, int c) {
  __shared__ bool sdata[BLOCKDIM];
  int ncells = f.system.grid.ncells();
  int tid = threadIdx.x;

  bool result = true;

  real firstValue = 0.0;
  for (int i = 0; i < ncells; i++)
    if (f.cellInGeometry(i)) {
      firstValue = f.valueAt(i, c);
      break;
    }

  for (int i = tid; i < ncells; i += BLOCKDIM) {
    if (!f.cellInGeometry(i))
      continue;

    if (f.valueAt(i, c) != firstValue) {
      result = false;
      break;
    }
  }

  sdata[tid] = result;
  __syncthreads();

  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] = sdata[tid] && sdata[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    *isUniform = sdata[0];
}

bool isUniformFieldComponent(const Field& f, int comp) {
  GpuBuffer<bool> d_isUniform(1);

  cudaLaunchReductionKernel(k_isUniformComponent, d_isUniform.get(), f.cu(), comp);

  bool isUniform;
  checkCudaError(cudaMemcpyAsync(&isUniform, d_isUniform.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return isUniform;
}

bool isUniformField(const Field& f) {
  // A split field may be uniform on one rank only; a uniform Parameter on that
  // rank would then skip collective calls that the other ranks make.
  if (f.system()->isSplit())
    return false;
  for (int c = 0; c < f.ncomp(); c++) {
    if (!isUniformFieldComponent(f, c))
      return false;
  }
  return true;
}

__global__ void k_geometriesOverlap(bool* result,
                                    Grid grid1,
                                    bool const* geometry1,
                                    Grid grid2,
                                    bool const* geometry2,
                                    Grid overlapGrid) {
  __shared__ bool sdata[BLOCKDIM];
  int tid = threadIdx.x;

  int ncells = overlapGrid.ncells();

  bool found = false;
  for (int i = tid; i < ncells; i += BLOCKDIM) {
    int3 coo = overlapGrid.index2coord(i);

    // Should always be true if there is no geometry
    bool in1 = geometry1 ? geometry1[grid1.coord2index(coo)] : true;
    bool in2 = geometry2 ? geometry2[grid2.coord2index(coo)] : true;

    if (in1 && in2) {
      found = true;
      break;  // Once one overlap is found we can stop
    }
  }

  sdata[tid] = found;
  __syncthreads();

  // Reduce the block
  for (unsigned int s = BLOCKDIM / 2; s > 0; s >>= 1) {
    if (tid < s)
      sdata[tid] = sdata[tid] || sdata[tid + s];
    __syncthreads();
  }

  if (tid == 0)
    *result = sdata[0];
}

bool geometriesOverlap(Grid grid1,
                       bool const* geometry1,
                       Grid grid2,
                       bool const* geometry2,
                       Grid overlapGrid) {
  GpuBuffer<bool> d_result(1);
  cudaLaunchReductionKernel(k_geometriesOverlap, d_result.get(), grid1, geometry1,
                            grid2, geometry2, overlapGrid);

  bool result;
  checkCudaError(cudaMemcpyAsync(&result, d_result.get(), sizeof(bool),
                                 cudaMemcpyDeviceToHost, getCudaStream()));
  return result;
}
