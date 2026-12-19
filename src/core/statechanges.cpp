#include "statechanges.hpp"

static long long changes = 0;
static long long step = 0;
static int stage = -1;  // -1: not in a step
static double time = 0;
static bool smooth = true;

long long stateChanges() {
  return changes;
}

void markStateChange() {
  if (stage < 0)
    changes++;
}

int timeStepStage() {
  return stage;
}

long long timeStepNumber() {
  return step;
}

double timeStepTime() {
  return time;
}

bool timeStepSmooth() {
  return smooth;
}

TimeStepScope::TimeStepScope(bool s) {
  step++;
  stage = 0;
  smooth = s;
}

TimeStepScope::~TimeStepScope() {
  stage = -1;
}

void TimeStepScope::setStage(int s, double t) {
  stage = s;
  time = t;
}
