#include "cudastream.hpp"

cudaStream_t stream0;

cudaStream_t getCudaStream() {
  // Keep this a blocking stream: cuRAND and the plain cudaMemcpy calls run on
  // the legacy default stream and rely on it to keep the order of the work.
  if (!stream0)
    cudaStreamCreate(&stream0);
  return stream0;
}

bool cudaStreamCreated() {
  return stream0 != nullptr;
}
