# quantbench

C++20 numeric precision and quantization benchmarking harness comparing `FP32` baselines against `FP16`, `INT8`, and nibble-packed `INT4` representations.

## Features

- **IEEE 754 `FP16` (`binary16`) bit-level conversion** (`fp32_to_fp16` / `fp16_to_fp32`) using `std::bit_cast` with round-to-nearest-even, subnormals, `Inf`, and `NaN` handling.
- **Symmetric `INT8` quantization** (`[-127, 127]`) and integer-accumulated dot product kernel.
- **Nibble-packed symmetric `INT4` quantization** (`[-7, 7]` packed two values per byte) with odd-length support and packed dot product kernel.
- **Accuracy & Footprint Metrics**: RMSE, max absolute error, cosine similarity, dot-product relative error, memory compression ratio, and average latency.
- **Python Report Script**: `scripts/analyze.py` converts `--csv` output into a clean Markdown summary table.

## Build & Run

### Using `make`
```bash
make test
make run
```

### Generate Markdown Summary via Python
```bash
./build/quantbench --csv | python3 scripts/analyze.py
```

### Using `cmake`
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/quantbench
```
