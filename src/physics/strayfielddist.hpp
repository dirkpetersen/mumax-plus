#pragma once

#include <memory>

#include "strayfield.hpp"

/** Demag of a magnet that is split over MPI ranks (a distributed world): the
 *  FFT convolution of StrayFieldFFTExecutor, with the FFT and the kernel split
 *  along y over the ranks. Each rank computes only its own rows of the demag
 *  kernel. Every rank must call exec() together. */
class StrayFieldDistExecutor : public StrayFieldExecutor {
 public:
  /** @throws std::runtime_error in a build without MPI, or when the source
   *  and the destination are not the same split system (only demag). */
  StrayFieldDistExecutor(const Magnet* magnet,
                         std::shared_ptr<const System> system,
                         int order,
                         double eps,
                         double switchingradius);
  ~StrayFieldDistExecutor();

  Field exec() const;
  Method method() const { return StrayFieldExecutor::METHOD_FFT; }
  int order() const { return order_; }
  double eps() const { return eps_; }
  double switchingradius() const { return switchingradius_; }
  /** @throws std::runtime_error: no rank holds the whole kernel. */
  const StrayFieldKernel& kernel() const;

 private:
  struct Impl;  // keeps MPI and cuFFT out of this header
  std::unique_ptr<Impl> impl_;
  int order_;
  double eps_, switchingradius_;
};
