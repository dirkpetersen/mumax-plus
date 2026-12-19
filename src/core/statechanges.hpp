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
/** Number of the Runge-Kutta step in progress (counts all steps). */
long long timeStepNumber();
/** Time of the stage in progress, in double precision also in a single
 *  precision build: the solver time is a float there. */
double timeStepTime();
/** False in a step with a noise term (temperature): its field is random. */
bool timeStepSmooth();

/** Marks its scope as one Runge-Kutta step. */
class TimeStepScope {
 public:
  explicit TimeStepScope(bool smooth);
  ~TimeStepScope();
  TimeStepScope(const TimeStepScope&) = delete;
  TimeStepScope& operator=(const TimeStepScope&) = delete;
  void setStage(int stage, double time);
};
