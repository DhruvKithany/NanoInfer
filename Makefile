# Legacy toy prototype (4-layer, 4-head, d=128, vocab=512, random weights).
# The primary GPT-2 124M runtime is built with CMake into build/nanoinfer.
CXX := g++
CXXFLAGS := -O3 -std=c++20 -static

ifeq ($(OS),Windows_NT)
	TARGET := nanoinfer_toy.exe
else
	TARGET := nanoinfer_toy
endif

all: $(TARGET)

$(TARGET): src/nanoinfer.cpp
	$(CXX) $(CXXFLAGS) src/nanoinfer.cpp -o $(TARGET)

test: $(TARGET)
	python tests/test_inference.py

bench: $(TARGET)
	python benchmarks/bench_kv_quant.py
