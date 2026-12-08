# GPU-Accelerated Image Processing Engine (OpenACC)

A C++ image processing pipeline accelerated with **OpenACC** directives for GPU offloading. Built for **Parallel Programming (CSC-4110)**, the application reads and writes ASCII PPM (`P3`) images, chains multiple user-selected filters in a single pass, and includes a custom **Julia-set fractal warp & tinting** filter alongside classic pixel and convolution operations.

**Contributors:** Adoniram Franchuk, Luke Martin, Jakob Thompson, Jubayer Al Mahmud, and Nick Roggenbuck

---

## Visual Showcase

| Original | Blurred (`blur`) | Sepia (`sepia`) | Fractal Warp (`fractal`) |
| :---: | :---: | :---: | :---: |
| ![Original](docs/images/original.png) | ![Blur](docs/images/blur.png) | ![Sepia](docs/images/sepia.png) | ![Fractal](docs/images/fractal.png) |

---

## OpenACC Parallelization & Performance

The engine uses `parallel`, `data`, `loop`, `collapse`, `private`, `copy`, `copyin`, and `copyout` OpenACC directives in [`src/ImageEditor.cpp`](src/ImageEditor.cpp):

- **Explicit Parallelism (`parallel`):** Marks loops explicitly for parallel execution rather than leaving parallelization decisions to the compiler (`kernels`).
- **GPU Offloading & Fallback:** When compiled with `g++ -fopenacc -O3`, work offloads to the GPU (falling back to single-threaded CPU execution if GPU offload is unavailable).
- **Speedup:** Achieved **~3x to 4x speedup** on GPU hardware, most noticeably on `blur` with high strength values and on larger images such as `samples/dsuArch.ppm`.
- **Clean Timing:** `std::chrono::steady_clock` times only the filter pipeline itself, excluding user input and PPM file I/O.

---

## Features & Filters

All filters operate on flattened RGB pixel buffers (`std::vector<int>`):

1. **Blur (`blur`)** — Configurable neighborhood blur (`strength` 1–100) with optional distance-weighted smoothing (`smooth` mode). Uses `#pragma acc parallel loop copyin(cpyPtr[0:size]) copyout(pixPtr[0:size])` with `private` per-thread accumulators to avoid read/write data hazards.
2. **Multi-Pass Box Blur (`blur2`)** — 3×3 neighbor-averaging pass that can be repeated `N` times.
3. **Invert (`invert`)** — Per-channel inversion (`255 - value`) parallelized across all RGB elements.
4. **Grayscale (`grayscale`)** — Per-pixel RGB mean luminance conversion parallelized with `#pragma acc parallel loop`.
5. **Sepia (`sepia`)** — W3C standard sepia color-matrix transformation with channel clamping to `[0, 255]`.
6. **Noise (`noise`)** — Configurable random per-channel perturbation (`strength` 1–200) clamped to `[0, 255]`.
7. **Pixel Max (`pixelMax`)** — Isolates the dominant RGB channel per pixel and zeros out the remaining channels.
8. **Fractal Warp (`fractal`)** — Maps each pixel to the complex plane, iterates $z = z^2 + c$ with derivative tracking for distance estimation, warps sampling coordinates along contour/spiral tangent vectors with bilinear interpolation, and blends cosine-palette rim highlights across **7 Julia-set presets**:
   - `1` Disconnected Julia Set
   - `2` Seahorse Spirals
   - `3` Lightning Dendrites
   - `4` San Marco Cathedral
   - `5` Douady's Rabbit
   - `6` Siegel Disk Vortex
   - `7` Galaxy Pinwheel

---

## Repository Structure

```text
ImageProcessingProject/
├── src/
│   └── ImageEditor.cpp      # Main OpenACC image processor & CLI
├── samples/                 # Sample PPM images (e.g., dsuPPM.ppm, dsuArch.ppm)
├── docs/images/             # PNG previews for documentation & case study
├── Makefile                 # CPU, OpenACC GCC, and NVIDIA HPC build targets
├── README.md
└── CASE_STUDY.md            # Portfolio case study write-up
```

---

## Build & Run

### Using `make`
```bash
make cpu        # Serial CPU baseline (g++ -O3)
make openacc    # OpenACC GPU offload via GCC (g++ -fopenacc -O3)
make gpu        # OpenACC GPU build via NVIDIA HPC SDK (nvc++)
make multicore  # OpenACC multicore CPU build via NVIDIA HPC SDK (nvc++)
```

### Manual Build Commands
```bash
# OpenACC GPU offload (GCC)
g++ -fopenacc -O3 src/ImageEditor.cpp -o image_editor_acc
./image_editor_acc samples/dsuPPM.ppm

# Serial CPU baseline
g++ -O3 -std=c++17 src/ImageEditor.cpp -o image_editor_cpu
./image_editor_cpu samples/dsuPPM.ppm
```

### Interactive Usage
1. Pass an input `.ppm` (`P3`) path as the first CLI argument (defaults to `samples/dsuPPM.ppm` if omitted; `samples/dsuArch.ppm` is also included for larger-resolution testing).
2. Queue one or more filters and their parameters from the interactive menu.
3. Enter any non-menu number (e.g., `0` or `9`) to execute the queued pipeline.
4. The program times the full edit pipeline and writes the result to `output.ppm`.

---

## Tech Stack
- **Language:** C++17 (STL `vector`, `queue`, `fstream`, `chrono`, `cmath`)
- **Parallelism:** OpenACC (`parallel`, `data`, `loop`, `collapse`, `private`, `copy`, `copyin`, `copyout`)
- **Image Format:** Netpbm ASCII PPM (`P3`)
- **Storage:** Git LFS for `.ppm` sample assets
