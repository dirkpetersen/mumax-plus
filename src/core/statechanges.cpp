#include "statechanges.hpp"

static long long changes = 0;
static int stage = -1;  // -1: not in a step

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

TimeStepScope::TimeStepScope() {
  stage = 0;
}

TimeStepScope::~TimeStepScope() {
  stage = -1;
}

void TimeStepScope::setStage(int s) {
  stage = s;
}
