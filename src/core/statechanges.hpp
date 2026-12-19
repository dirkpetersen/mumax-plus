#pragma once

// Changes of variables and parameters made outside a time step. Values that
// are kept from earlier steps (the demag extrapolation) are dropped after such
// a change. Changes inside a Runge-Kutta step are part of the step.

/** Number of changes so far. */
long long stateChanges();
/** Counts a change, unless it is made inside a time step. */
void markStateChange();
/** Stage of the Runge-Kutta step in progress, -1 outside a step. */
int timeStepStage();

/** Marks its scope as a Runge-Kutta step; setStage tells the stage. */
class TimeStepScope {
 public:
  TimeStepScope();
  ~TimeStepScope();
  TimeStepScope(const TimeStepScope&) = delete;
  TimeStepScope& operator=(const TimeStepScope&) = delete;
  void setStage(int stage);
};
