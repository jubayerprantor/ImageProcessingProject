## 1. Overview & Motivation

Digital image processing is naturally data-parallel: operations such as color-space conversion, neighborhood convolution, and coordinate warping evaluate the same mathematical kernel across hundreds of thousands or millions of independent pixels. On a single CPU thread, high-radius blurs and iterative complex-plane fractals scale poorly as image resolution grows.

For our Parallel Programming (`CSC-4110`) semester project, we built a dependency-free C++ image processing engine accelerated with **OpenACC**. Rather than relying on external image or GPU libraries, we parsed raw ASCII PPM (`P3`) pixel streams directly into contiguous memory and used compiler-guided OpenACC directives to offload compute-intensive loops to accelerator hardware while preserving full portability to standard CPU compilers.

## 2. System Architecture & Data Layout

All image processing kernels live in `src/ImageEditor.cpp`.

```svg
<!-- caption: End-to-end OpenACC image processing pipeline from PPM ingestion to output serialization -->
<svg viewBox="0 0 760 150" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="35" width="130" height="70" rx="6" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="75" y="65" text-anchor="middle" font-family="monospace" font-size="12" fill="currentColor">PPM (P3) File</text>
  <text x="75" y="85" text-anchor="middle" font-family="monospace" font-size="10" fill="currentColor" opacity="0.7">W x H x 3 ints</text>

  <line x1="140" y1="70" x2="175" y2="70" stroke="currentColor" stroke-width="1.5"/>
  <polygon points="175,66 183,70 175,74" fill="currentColor"/>

  <rect x="183" y="35" width="145" height="70" rx="6" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="255" y="65" text-anchor="middle" font-family="monospace" font-size="12" fill="currentColor">Command Queue</text>
  <text x="255" y="85" text-anchor="middle" font-family="monospace" font-size="10" fill="currentColor" opacity="0.7">vector + queue</text>

  <line x1="328" y1="70" x2="363" y2="70" stroke="currentColor" stroke-width="1.5"/>
  <polygon points="363,66 371,70 363,74" fill="currentColor"/>

  <rect x="371" y="20" width="195" height="100" rx="6" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="468" y="50" text-anchor="middle" font-family="monospace" font-size="12" fill="currentColor">OpenACC Kernels</text>
  <text x="468" y="72" text-anchor="middle" font-family="monospace" font-size="10" fill="currentColor" opacity="0.7">copyin / copyout</text>
  <text x="468" y="90" text-anchor="middle" font-family="monospace" font-size="10" fill="currentColor" opacity="0.7">parallel loop / collapse(2)</text>

  <line x1="566" y1="70" x2="601" y2="70" stroke="currentColor" stroke-width="1.5"/>
  <polygon points="601,66 609,70 601,74" fill="currentColor"/>

  <rect x="609" y="35" width="140" height="70" rx="6" fill="none" stroke="currentColor" stroke-width="1.5"/>
  <text x="679" y="65" text-anchor="middle" font-family="monospace" font-size="12" fill="currentColor">output.ppm</text>
  <text x="679" y="85" text-anchor="middle" font-family="monospace" font-size="10" fill="currentColor" opacity="0.7">steady_clock ms</text>
</svg>
```

### Interleaved RGB Memory Layout

Every image of dimensions $W \times H$ is stored as a flattened 1D `std::vector<int>` of length $N = 3WH$ in row-major interleaved RGB order:

$$
\text{index}(x, y, c) = (y \cdot W + x) \cdot 3 + c, \quad c \in \{0, 1, 2\}
$$

Using a contiguous 1D `std::vector<int>` lets us pass raw `.data()` pointers directly to OpenACC `copy`, `copyin`, and `copyout` clauses without pointer-chasing or manual 2D device allocation.

### Pipeline Execution (`main`)

1. **PPM Ingestion:** Reads the `P3` header (`width`, `height`, `colorSize`) and validates `originalPixels.size() % 3 == 0` and `originalPixels.size() == width * height * 3`.
2. **Command Queuing:** An interactive CLI menu pushes filter IDs into `std::vector<int> commands` and their parameters into `std::queue<int> args`, decoupling user input from kernel execution.
3. **Timed Execution:** `std::chrono::steady_clock` wraps only the filter dispatch loop (excluding file I/O) and reports total runtime in milliseconds and seconds.
4. **Serialization:** Writes the transformed RGB buffer to `output.ppm`.

## 3. Kernel-by-Kernel Mathematical Breakdown

### `grayscale(vector<int> &originalPixels)`

Converts each pixel to a uniform luminance value using the unweighted arithmetic mean of its three channels:

$$
Y = \left\lfloor \frac{R + G + B}{3} \right\rfloor, \quad (R', G', B') = (Y, Y, Y)
$$

- **Loop & Stride:** Iterates `i` from `0` to `size - 1` with stride `3` (one iteration per pixel).
- **OpenACC Directive:** `#pragma acc parallel loop copy(pixels[0:size])`
- **Parallelism:** Embarrassingly parallel with zero inter-pixel dependencies and in-place writes.

![Grayscale filter output computing unweighted RGB mean luminance per pixel](https://cdn.sanity.io/images/REPLACE_WITH_GRAYSCALE_PNG)

### `invert(vector<int> &originalPixels)`

Computes the 8-bit additive complement of every color channel independently:

$$
C'_i = 255 - C_i, \quad i \in [0, 3WH)
$$

- **Loop & Stride:** Iterates over every scalar element with stride `1`.
- **OpenACC Directive:** `#pragma acc parallel loop copy(pixels[0:size])`

![Invert filter output applying 255 minus channel value across all RGB elements](https://cdn.sanity.io/images/REPLACE_WITH_INVERT_PNG)

### `blur(vector<int> &originalPixels, int height, int width, bool smooth, int strength)`

Applies a configurable 2D spatial convolution over a square window of radius $s = \max(0, \text{strength})$.

1. **1D-to-2D Coordinate Recovery:** For pixel offset `i` (stride `3`):

$$
y_{\text{cur}} = \left\lfloor \frac{i / 3}{W} \right\rfloor, \quad x_{\text{cur}} = \frac{i}{3} - y_{\text{cur}} \cdot W
$$

2. **Boundary-Clamped Window:** Iterates $y \in [-s, s]$ and $x \in [-s, s]$, skipping neighbors outside $[0, H) \times [0, W)$. Neighbor buffer offset is:

$$
\text{pos} = \big((y_{\text{cur}} + y) \cdot W + (x_{\text{cur}} + x)\big) \cdot 3
$$

3. **Kernel Weights:** Uses $w(x, y) = 1$ for uniform box blur (`smooth == false`), or a Manhattan-distance pyramid weight when `smooth == true`:

$$
w(x, y) = \big(2s - (|x| + |y|)\big) + 1
$$

4. **Normalized Output:**

$$
C' = \left\lfloor \frac{\sum_{(x,y) \in \Omega} w(x,y) \cdot C_{\text{copy}}(x_{\text{cur}} + x,\; y_{\text{cur}} + y)}{\sum_{(x,y) \in \Omega} w(x,y)} \right\rfloor
$$

```cpp
#pragma acc parallel loop copyin(cpyPtr[0:size]) copyout(pixPtr[0:size]) \
    private(rAvg, gAvg, bAvg, pixelsChecked, curY, curX, newX, newY, pos, weight)
```

> Reading from an immutable `pixelsCopy` (`copyin`) while writing to `originalPixels` (`copyout`) prevents read-after-write data hazards across parallel threads.

![Smooth Manhattan-weighted blur output with OpenACC copyin and copyout double-buffering](https://cdn.sanity.io/images/REPLACE_WITH_BLUR_PNG)

### `blur2(vector<int> &originalPixels, int width)`

An alternative fixed $3 \times 3$ Moore-neighborhood box blur using direct 1D pointer offsets instead of 2D coordinate reconstruction. For each pixel at index `i`, it samples up to 9 positions:

$$
\{i,\; i \pm 3,\; i \pm 3W,\; i \pm 3W \pm 3\}
$$

checked against `[0, size)`, and divides each channel sum by the valid neighbor `count` before writing to `copyPtr`. Parallelized with `#pragma acc parallel loop copy(pixels[0:size])`.

![Multi-pass 3x3 Moore-neighborhood box blur output using 1D pointer offsets](https://cdn.sanity.io/images/REPLACE_WITH_BLUR2_PNG)

### `noise(vector<int> &originalPixels, int strength)`

Adds random per-channel perturbation bounded to `[0, 255]`. For each channel $C_i$, it draws a random sign $b \in \{0, 1\}$ and magnitude $\delta = \text{rand}() \bmod \text{strength}$:

$$
C'_i = \begin{cases} \min(C_i + \delta,\; 255) & \text{if } b = 0 \\ \max(C_i - \delta,\; 0) & \text{if } b = 1 \end{cases}
$$

- **OpenACC Directive:** `#pragma acc parallel loop copy(pixels[0:size])`
- **Tradeoff:** `std::rand()` relies on global host state; while valid in CPU/multicore targets, discrete GPU offloading in production requires a stateless per-thread PRNG.

![Random per-channel noise perturbation clamped to 0-255](https://cdn.sanity.io/images/REPLACE_WITH_NOISE_PNG)

### `pixelMax(vector<int> &originalPixels)`

Isolates the dominant color channel(s) per pixel by computing $M = \max(R, G, B)$ and zeroing out any channel strictly less than $M$:

$$
C'_k = \begin{cases} C_k & \text{if } C_k = M \\ 0 & \text{otherwise} \end{cases}, \quad k \in \{R, G, B\}
$$

- **OpenACC Directive:** `#pragma acc parallel loop copy(pixels[0:size])`

![Pixel Max filter isolating the dominant RGB channel per pixel](https://cdn.sanity.io/images/REPLACE_WITH_PIXELMAX_PNG)

### `sepia(vector<int> &originalPixels)`

Applies the standard W3C Filter Effects Level 1 linear RGB color-transformation matrix, truncated to integers and clamped at `255`:

$$
\begin{bmatrix} R' \\ G' \\ B' \end{bmatrix} = \min\!\left(255,\; \left\lfloor \begin{bmatrix} 0.393 & 0.769 & 0.189 \\ 0.349 & 0.686 & 0.168 \\ 0.272 & 0.534 & 0.131 \end{bmatrix} \begin{bmatrix} R \\ G \\ B \end{bmatrix} \right\rfloor \right)
$$

- **OpenACC Directive:** `#pragma acc parallel loop copy(pixels[0:size])`

![Sepia filter output using the W3C linear RGB transformation matrix](https://cdn.sanity.io/images/REPLACE_WITH_SEPIA_PNG)

### `fractal(vector<int> &originalPixels, int width, int height, int fractalPreset)`

The flagship compute kernel of the project. It evaluates a **Julia set** ($z_{n+1} = z_n^2 + c$) per pixel, estimates distance to the fractal boundary using complex derivatives, warps the source image along contour/spiral vector fields with bilinear interpolation, and blends cosine-palette rim lighting.

| Preset | Name | $c_r$ | $c_i$ | `zoom` | `maxIter` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `1` | Disconnected Julia Set | `-0.55` | `0.52` | `1.25` | `120` |
| `2` | Seahorse Spirals | `-0.74543` | `0.11301` | `1.20` | `180` |
| `3` | Lightning Dendrites | `-0.80` | `0.156` | `1.30` | `150` |
| `4` | San Marco Cathedral | `-0.75` | `0.00` | `1.35` | `120` |
| `5` | Douady's Rabbit | `-0.123` | `0.745` | `1.25` | `120` |
| `6` | Siegel Disk Vortex | `-0.39054` | `-0.58679` | `1.15` | `160` |
| `7` | Galaxy Pinwheel | `-0.77568` | `0.13647` | `1.20` | `220` |

#### Complex-Plane Mapping & Derivative Tracking

Each pixel $(p_x, p_y)$ is mapped to $z_0 = z_{r,0} + i z_{i,0}$ scaled by $\min(W, H)$ so the fractal remains aspect-proportional:

$$
z_{r,0} = \frac{p_x - W/2}{0.5 \cdot \min(W, H)} \cdot \text{zoom}, \quad z_{i,0} = \frac{p_y - H/2}{0.5 \cdot \min(W, H)} \cdot \text{zoom}
$$

Starting from $dz_0 = 1 + 0i$, each iteration updates the complex derivative and orbit while saving early states $z_1$ and $z_2$:

$$
dz_{n+1} = 2 z_n dz_n = 2(z_r dz_r - z_i dz_i) + i \cdot 2(z_r dz_i + z_i dz_r)
$$

$$
z_{n+1} = z_n^2 + c = (z_r^2 - z_i^2 + c_r) + i(2 z_r z_i + c_i)
$$

#### Smooth Escape-Time & Distance Estimation

When $|z|^2 = z_r^2 + z_i^2 > 64.0$, the point escapes and a continuous iteration count $\nu$ eliminates color banding:

$$
\nu = \text{iter} + 1 - \log_2\!\left(\frac{1}{2}\log_2(|z|^2)\right)
$$

Using the derivative magnitude $|dz|$, the Milnor/Hubbard–Douady **distance estimate** to the Julia boundary is:

$$
d_{\text{est}} = \frac{0.5 \cdot |z| \cdot \ln|z|}{|dz| + 10^{-12}}
$$

Normalizing $\hat{z} = z / (|z| + 10^{-12})$ and $\widehat{dz} = dz / (|dz| + 10^{-12})$ yields the local contour normal (**flow direction**) $\mathbf{F}$ and orthogonal **spiral tangent** $\mathbf{T}$:

$$
\mathbf{F} = \begin{pmatrix} \hat{z}_r \widehat{dz}_r + \hat{z}_i \widehat{dz}_i \\ \hat{z}_i \widehat{dz}_r - \hat{z}_r \widehat{dz}_i \end{pmatrix}, \quad \mathbf{T} = \begin{pmatrix} -F_y \\ F_x \end{pmatrix}
$$

#### Coordinate Warping & Bilinear Sampling

A blended base coordinate $\mathbf{s} = 0.62 \mathbf{z}_0 + 0.28 \mathbf{z}_1 + 0.10 \mathbf{z}_2$ is displaced for escaped pixels by a two-harmonic wave $H = \sin(1.65\nu) + 0.45\sin(3.30\nu)$:

$$
\mathbf{s} \leftarrow \mathbf{s} + 0.135 H \mathbf{F} + 0.085 \mathbf{T}
$$

Near the fractal boundary ($d_{\text{est}} < 0.14$), a quadratic curl term $\text{curl} = \left(\frac{0.14 - d_{\text{est}}}{0.14}\right)^2$ adds tighter spiral distortion:

$$
\mathbf{s} \leftarrow \mathbf{s} + (0.12 \mathbf{F} + 0.10 \mathbf{T}) \cdot \text{curl}
$$

The warped coordinates are normalized to UV space with aspect correction ($\text{aspect} = W/H$), folded with a triangle-wave mirror so out-of-bounds samples reflect seamlessly, and sampled via **bilinear interpolation**:

$$
I(x_0 + dx, y_0 + dy) = \sum_{a,b \in \{0,1\}} w_{ab} \cdot I(x_0 + a, y_0 + b)
$$

where $w_{00} = (1-dx)(1-dy)$, $w_{10} = dx(1-dy)$, $w_{01} = (1-dx)dy$, and $w_{11} = dx \cdot dy$.

#### Fold Seams, Cosine Palette & Mask Blending

- **Internal Fold Seams:** Evaluates $\text{fold} = z_{r,1} z_{i,1} + 0.5(z_{r,2} - z_{i,2})$; when $|((1.6 \cdot \text{fold} + 100) \bmod 1) - 0.5| > 0.475$, RGB is darkened by $(0.35, 0.42, 0.52)$ to etch crisp crack lines.
- **Wave Shading:** Escaped pixels are modulated by $1 + 0.16 \cos(1.65\nu)$.
- **Cosine Palette & Rim Glow:** With $t = 0.055\nu$ and $\text{rim} = \min(e^{-75 d_{\text{est}}}, 1)$, each channel is tinted via $255(a_c + b_c \cos(2\pi(t + \phi_c)))$ and blended `62%` warped photo / `38%` tinted palette + rim highlight.
- **Recessed Shadow & Spatial Mask:** A narrow shadow band ($1 - 0.28\frac{0.032 - d_{\text{est}}}{0.016}$ for $0.016 \le d_{\text{est}} < 0.032$) and two masks ($\text{iterMask} = \text{clamp}(\frac{\nu - 6.8}{2.2}, 0, 1)$, $\text{distMask} = \text{clamp}(\frac{0.018 - d_{\text{est}}}{0.008}, 0, 1)$) combine with radial center falloff to clamp the final output to `[0, 255]`.

```cpp
#pragma acc data copyin(in_ptr[0:totalElements]) copyout(out_ptr[0:totalElements])
{
    #pragma acc parallel loop collapse(2)
    for (int py = 0; py < height; py++) {
        for (int px = 0; px < width; px++) { /* ... */ }
    }
}
```

![Julia-set fractal warp output with distance-estimated contour flow, fold seams, and rim lighting](https://cdn.sanity.io/images/REPLACE_WITH_FRACTAL_PNG)

## 4. Visual Results

> Drag-and-drop your converted `.png` outputs in Sanity Studio to replace the placeholder URLs below. Never leave alt text generic—it renders as the visible `JetBrains Mono` figure caption.

![Original DSU Campus PPM input before applying parallel filters](https://cdn.sanity.io/images/REPLACE_WITH_ORIGINAL_PNG)

![Smooth Manhattan-weighted blur applied with OpenACC double-buffering](https://cdn.sanity.io/images/REPLACE_WITH_BLUR_PNG)

![Julia-set fractal warp (Galaxy Pinwheel) with distance-estimated contour flow and rim highlights](https://cdn.sanity.io/images/REPLACE_WITH_FRACTAL_PNG)

## 5. Performance & Benchmarking

Execution time is measured around the filter queue in `main()` using `std::chrono::steady_clock`, isolating kernel execution from user input and PPM disk I/O.

> **Benchmark Status:** During course testing on the GPU server (`g++ -fopenacc -O3`), we observed roughly **3x to 4x speedup** over single-threaded CPU fallback—most noticeably on high-strength `blur` passes and larger images such as `dsuArch.ppm`. The table below shows our measured serial CPU (`g++ -O3`) baseline on `dsuPPM.ppm` (`1350 × 900`); exact per-kernel OpenACC GPU timings will be added once exported from the server.

| Test Image | Resolution | Filter / Parameters | Serial CPU (`g++ -O3`) | OpenACC GPU (`g++ -fopenacc -O3`) | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dsuPPM.ppm` | `1350 × 900` | `blur` (smooth, strength 15) | `1340 ms` | *Pending server export* | *~3–4× observed* |
| `dsuPPM.ppm` | `1350 × 900` | `fractal` (Preset 7: Galaxy Pinwheel) | `271 ms` | *Pending server export* | *Pending* |
| `dsuPPM.ppm` | `1350 × 900` | `blur2` (10 passes) | `108 ms` | *Pending server export* | *Pending* |
| `dsuPPM.ppm` | `1350 × 900` | `noise` (strength 50) | `43 ms` | *Pending server export* | *Pending* |
| `dsuPPM.ppm` | `1350 × 900` | `sepia` / `grayscale` / `invert` | `2–3 ms` | *Pending server export* | *Memory-bound* |
| `dsuPPM.ppm` | `1350 × 900` | `pixelMax` | `1 ms` | *Pending server export* | *Memory-bound* |

## 6. Key Engineering Takeaways

- **Preventing Data Races:** Separating `copyin` and `copyout` buffers in `blur` and `fractal` is essential whenever parallel threads read neighboring or warped coordinates.
- **Loop Collapsing for 2D Grids:** `collapse(2)` in `fractal` exposes $W \times H$ independent work items to the GPU scheduler instead of parallelizing only over image rows.
- **Arithmetic Intensity vs. Memory Bandwidth:** Pointwise filters (`invert`, `grayscale`, `sepia`) are memory-bound, whereas `fractal` (up to 220 complex iterations, transcendental math, and bilinear sampling per pixel) is compute-bound—making it an ideal workload for GPU acceleration.
