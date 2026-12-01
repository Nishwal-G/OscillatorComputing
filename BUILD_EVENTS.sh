#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
eigen="${EIGEN_INCLUDE:-src/eigen-3.4.0}"
if [ ! -f "$eigen/Eigen/Dense" ]; then
  if [ -f /usr/include/eigen3/Eigen/Dense ]; then eigen=/usr/include/eigen3
  elif command -v brew >/dev/null && [ -f "$(brew --prefix eigen)/include/eigen3/Eigen/Dense" ]; then
    eigen="$(brew --prefix eigen)/include/eigen3"
  else echo 'Eigen not found. Set EIGEN_INCLUDE to the directory containing Eigen/Dense.' >&2; exit 1; fi
fi
# Separate output, atomic replacement: never overwrite a running production binary.
${CXX:-g++} -O3 -std=c++17 -Wall -Wextra -I"$eigen" -Isrc \
 src/main.cpp src/Simulation.cpp src/PhysicsEngine.cpp -o src/rowers_events.new
mv src/rowers_events.new src/rowers_events
