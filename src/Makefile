CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -march=native
EIGEN_INCLUDE ?= $(firstword $(wildcard eigen-3.4.0 /usr/include/eigen3 /opt/homebrew/include/eigen3 /usr/local/include/eigen3))
ifeq ($(strip $(EIGEN_INCLUDE)),)
EIGEN_INCLUDE := eigen-3.4.0
endif
CPPFLAGS += -I$(EIGEN_INCLUDE) -I.
SOURCES := main.cpp Simulation.cpp PhysicsEngine.cpp
OBJECTS := $(SOURCES:.cpp=.o)
TARGET := rowers
EIGEN_URL := https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.cpp $(EIGEN_INCLUDE)/Eigen/Dense
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

eigen-3.4.0/Eigen/Dense:
	curl --fail -L $(EIGEN_URL) -o eigen.tar.gz
	tar -xzf eigen.tar.gz
	rm eigen.tar.gz

events:
	cd .. && EIGEN_INCLUDE="$(abspath $(EIGEN_INCLUDE))" bash BUILD_EVENTS.sh

clean:
	rm -f $(TARGET) $(OBJECTS) $(OBJECTS:.o=.d)

distclean: clean
	rm -rf eigen-3.4.0

help:
	@echo 'make            Build the trajectory solver'
	@echo 'make events     Build the event-recording solver (requires Eigen)'
	@echo 'make clean      Remove trajectory solver and object files'
	@echo 'make distclean  Also remove locally downloaded Eigen'

.PHONY: all events clean distclean help
-include $(OBJECTS:.o=.d)
