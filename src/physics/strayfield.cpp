#include "strayfield.hpp"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "altermagnet.hpp"
#include "antiferromagnet.hpp"
#include "dist.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "magnet.hpp"
#include "ncafm.hpp"
#include "parameter.hpp"
#include "statechanges.hpp"
#include "strayfieldbrute.hpp"
#include "strayfielddist.hpp"
#include "strayfieldfft.hpp"
#include "system.hpp"
#include "world.hpp"

std::unique_ptr<StrayFieldExecutor> StrayFieldExecutor::create(
    const Magnet* magnet,
    std::shared_ptr<const System> system,
    Method method,
    int order,
    double eps,
    double switchingradius) {
  // a split magnet has its own executor, whatever the method
  if (system->isSplit() || magnet->system()->isSplit())
    return std::make_unique<StrayFieldDistExecutor>(magnet, system, order, eps,
                                                    switchingradius);
  switch (method) {
    case StrayFieldExecutor::METHOD_AUTO:
      // TODO: make smart choice (dependent on the
      // grid sizes) when choosing between fft or
      // brute method. For now, we choose fft method
      return std::make_unique<StrayFieldFFTExecutor>(magnet, system, order, eps,
                                                     switchingradius);
    case StrayFieldExecutor::METHOD_FFT:
      return std::make_unique<StrayFieldFFTExecutor>(magnet, system, order, eps,
                                                     switchingradius);
    case StrayFieldExecutor::METHOD_BRUTE:
      return std::make_unique<StrayFieldBruteExecutor>(magnet, system, order, eps,
                                                       switchingradius);
    default:  // TODO: should it throw an error or default to METHOD_AUTO?
      throw std::invalid_argument("Stray field executor method number '" +
                                  std::to_string(method) + "' does not exist");
  }
}

StrayFieldExecutor::StrayFieldExecutor(const Magnet* magnet,
                                       std::shared_ptr<const System> system)
    : magnet_(magnet), system_(system) {}

StrayField::StrayField(const Magnet* magnet,
                       std::shared_ptr<const System> system,
                       StrayFieldExecutor::Method method,
                       int order,
                       double eps,
                       double switchingradius)
    : magnet_(magnet), system_(system) {
  history_.clear();  // another kernel
  executor_ =
      StrayFieldExecutor::create(magnet_, system_, method, order, eps, switchingradius);
}

StrayField::StrayField(const Magnet* magnet,
                       Grid grid,
                       StrayFieldExecutor::Method method,
                       int order,
                       double eps,
                       double switchingradius)
    : magnet_(magnet), executor_(nullptr) {
  system_ = std::make_shared<System>(magnet->world(), grid);
  history_.clear();  // another kernel
  executor_ =
      StrayFieldExecutor::create(magnet_, system_, method, order, eps, switchingradius);
}

StrayField::~StrayField() {}

void StrayField::setMethod(StrayFieldExecutor::Method method) {
  if (executor_->method() != method) {
    history_.clear();  // another kernel
  executor_ =
        StrayFieldExecutor::create(magnet_, system_, method, executor_->order(),
                                   executor_->eps(), executor_->switchingradius());
  }
}

void StrayField::setOrder(int order) {
  if (executor_->order() != order) {
    history_.clear();  // another kernel
  executor_ =
        StrayFieldExecutor::create(magnet_, system_, executor_->method(), order,
                                   executor_->eps(), executor_->switchingradius());
  }
}

void StrayField::setEps(double eps) {
  if (executor_->eps() != eps) {
    history_.clear();  // another kernel
    executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                           executor_->order(), eps,
                                           executor_->switchingradius());
  }
}

void StrayField::setSwitchingradius(double R) {
  if (executor_->switchingradius() != R) {
    history_.clear();  // another kernel
    executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                           executor_->order(), executor_->eps(), R);
  }
}

void StrayField::recreateStrayFieldExecutor() {
  executor_ = StrayFieldExecutor::create(magnet_, system_, executor_->method(),
                                         executor_->order(), executor_->eps(),
                                         executor_->switchingradius());
}

const Magnet* StrayField::source() const {
  return magnet_;
}

int StrayField::ncomp() const {
  return 3;
}

std::shared_ptr<const System> StrayField::system() const {
  return system_;
}

// Degree of the polynomial in time that gives the stray field at the later
// stages of a Runge-Kutta step from its values at stage 0 of the last steps
// (MUMAXPLUS_DEMAG_EXTRAPOLATION, 1 to 6); 0 (the default) computes it at every
// stage. It saves most of the stray field work, at the cost of a small error.
// Returns -1 for a bad value.
static int extrapolationDegree() {
  const char* env = std::getenv("MUMAXPLUS_DEMAG_EXTRAPOLATION");
  if (!env)
    return 0;
  std::string value(env);
  if (value.size() != 1 || value[0] < '0' || value[0] > '6')
    return -1;
  return value[0] - '0';
}

Field StrayField::eval() const {
  if (assuredZero()) {
    return Field(system(), ncomp(), 0.0);
  }
  if (degree_ < 0) {
    degree_ = extrapolationDegree();
    // exec() is collective in a split system: all ranks must decide alike
    if (system_->isSplit() || magnet_->system()->isSplit())
      degree_ = distBcastInt(degree_);
    if (degree_ < 0) {
      degree_ = 0;
      throw std::runtime_error("MUMAXPLUS_DEMAG_EXTRAPOLATION should be 0 to 6");
    }
  }
  int stage = timeStepStage();
  // outside a step (outputs, energies): the exact field, history kept
  if (degree_ == 0 || stage < 0)
    return executor_->exec();
  if (!timeStepSmooth()) {  // a random term (temperature): no smooth history
    history_.clear();
    return executor_->exec();
  }
  // a change outside a step, or a step without a value (such as a run with
  // the demag turned off) makes the old values useless
  long long step = timeStepNumber();
  if (historyChanges_ != stateChanges() || step > historyStep_ + 1) {
    history_.clear();
    historyChanges_ = stateChanges();
  }
  double t = timeStepTime();
  size_t points = static_cast<size_t>(degree_) + 1;
  if (stage > 0 && history_.size() == points) {
    // Lagrange polynomial through the stored points, in time relative to the
    // last point and scaled by the span, so that the weights stay well sized
    double t0 = history_.back().first;
    double span = t0 - history_.front().first;
    double x = (t - t0) / span;
    Field h(system(), ncomp(), 0.0);
    for (size_t j = 0; j < points; j++) {
      double w = 1, xj = (history_[j].first - t0) / span;
      for (size_t k = 0; k < points; k++)
        if (k != j) {
          double xk = (history_[k].first - t0) / span;
          w *= (x - xk) / (xj - xk);
        }
      addTo(h, static_cast<real>(w), history_[j].second);
    }
    return h;
  }
  Field h = executor_->exec();
  if (stage == 0) {
    // a step that is tried again starts at the same time: replace that point
    if (!history_.empty() && t <= history_.back().first) {
      if (t == history_.back().first)
        history_.pop_back();
      else
        history_.clear();
    }
    history_.emplace_back(t, h);
    historyStep_ = step;
    if (history_.size() > points)
      history_.pop_front();
  }
  return h;
}

std::string StrayField::unit() const {
  return "T";
}

bool StrayField::assuredZero() const {
  if (const Ferromagnet* mag = magnet_->asFM()) {
    return mag->msat.assuredZero();
  } else if (const HostMagnet* mag = magnet_->asHost()) {
    for (auto sub : mag->sublattices())
      if (!sub->msat.assuredZero()) {
        return false;
      }
    return true;
  } else {
    throw std::invalid_argument(
        "Cannot calculate strayfield since magnet is neither "
        "a Ferromagnet, a (non-collinear) "
        "Antiferromagnet/Ferrimagnet, nor an Altermagnet.");
  }
}
