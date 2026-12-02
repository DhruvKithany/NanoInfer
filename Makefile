CXX := g++
CXXFLAGS := -O3 -std=c++20 -static

all: nanoinfer.exe

nanoinfer.exe: src/nanoinfer.cpp
	$(CXX) $(CXXFLAGS) src/nanoinfer.cpp -o nanoinfer.exe

test: nanoinfer.exe
	python tests/test_inference.py

bench: nanoinfer.exe
	python benchmarks/bench_kv_quant.py
