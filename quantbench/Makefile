CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iinclude

BUILD_DIR := build
LIB_SRCS  := src/formats.cpp src/metrics.cpp

.PHONY: all run test clean

all: $(BUILD_DIR)/quantbench $(BUILD_DIR)/test_quantbench

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/quantbench: src/main.cpp $(LIB_SRCS) include/quantbench/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main.cpp $(LIB_SRCS) -o $@

$(BUILD_DIR)/test_quantbench: tests/test_quantbench.cpp $(LIB_SRCS) include/quantbench/*.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_quantbench.cpp $(LIB_SRCS) -o $@

test: $(BUILD_DIR)/test_quantbench
	./$(BUILD_DIR)/test_quantbench

run: $(BUILD_DIR)/quantbench
	./$(BUILD_DIR)/quantbench

clean:
	rm -rf $(BUILD_DIR)
