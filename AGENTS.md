# gpu-msss — AGENTS.md

## What this is

WebGPU implementation of the **Maximum Symmetric Surround Saliency** (MSSS) algorithm
from Achanta & Süsstrunk, ICIP 2010.

Port of the reference CPU C++ code in `example/SymmetricSurroundSaliency.cpp` to WGSL
compute shaders. Every per-pixel operation runs on GPU.

## Public API

```js
class MSSS {
  static async create(): MSSS
  async compute(imageData: { data: Uint8ClampedArray, width, height }): Uint8ClampedArray
  async computeBinarized(imageData, thresholdLow=30, thresholdHigh=70): Uint8ClampedArray
  async binarize(thresholdLow, thresholdHigh): Uint8ClampedArray
  destroy(): void
}
```

## Limitations

- **WebGPU required** — no CPU fallback.
- **Max image dimension** = 65535 px (WebGPU workgroup count limit). Practical max closer to 4K depending on GPU memory (~700 MB for 3840×2160).
- **Single-use pipeline**: `compute()` destroys and recreates the pipeline per call.
- **Binarize** matches ImageMagick `level()` + `quantize(2, dither=false)`.

## Code layout

- `src/msss.js` — public API entry point
- `src/pipeline.js` — WebGPU buffer creation, pipeline compilation, dispatch orchestration
- `src/shaders.js` — all 13 WGSL shaders as template strings
- `src/utils.js` — image decode/encode, MSE computation
- `demo/` — drag-and-drop demo application
- `test/validate.html` — self-contained validation vs reference images
- `example/` — reference CPU C++ implementation + test JPEGs (unchanged)

## Commands

```
npm install       # installs Vite (only dev dep)
npm run dev       # Vite dev server, opens /demo/
npm run build     # bundles demo + validation pages
```

Open `/demo/` for the demo, `/test/validate.html` for validation.

## GPU pipeline (13 compute shaders, all in src/shaders.js)

| Shader | Workgroup | Function |
|---|---|---|
| `rgb2lab` | 16×16 | sRGB gamma → XYZ (D65) → CIELAB |
| `gaussianX` | 16×16 | Horizontal blur, kernel [1,2,1], edge-adaptive |
| `gaussianY` | 16×16 | Vertical blur, kernel [1,2,1], edge-adaptive |
| `integralH` | 256×1 | Row-wise inclusive prefix scan (segmented) |
| `integralHFixup` | 256×1 | Adds cumulative segment offsets for row scans |
| `segScanH` | 1×1 | GPU exclusive prefix scan over segSumsH per row |
| `integralV` | 1×256 | Column-wise inclusive prefix scan (segmented) |
| `integralVFixup` | 1×256 | Adds cumulative segment offsets for column scans |
| `segScanV` | 1×1 | GPU exclusive prefix scan over segSumsV per column |
| `saliency` | 16×16 | Per-pixel: symmetric surround mean via integral image → squared LAB distance to smoothed pixel |
| `reduceMax` | 256 | Parallel tree reduction for global min+max |
| `normalize` | 16×16 | Scale to [0,255], pack as RGBA u32 |
| `binarize` | 16×16 | Threshold saliency map → B&W using low/high percentage thresholds |

## Data flow

```
Input (u32 RGBA)  ──rgb2lab──► LAB (vec3<f32>)
                                  ├──gaussianX──►gaussianY──► Smoothed LAB
                                  └──integralH──segScanH──fixup──integralV──segScanV──fixup──► Integral Image
                                  Smoothed LAB + Integral Image ──saliency──► Saliency (f32)
                                   ──reduceMax── (CPU readback) ──normalize──► Output (u32 RGBA)
                                   ──binarize──► B&W output (u32 RGBA, optional post-process)
```

Integral image uses 6 dispatches (2 horizontal + 2 vertical + 2 GPU prefix scans) in
a single submit — no CPU roundtrips. Segment-sum offsets are computed entirely on GPU.
Binarization is a separate async call after the main pipeline completes, using the
normalized saliency buffer as input.

## Validation

`test/validate.html` loads reference input and expected-output JPEGs, runs the full
GPU pipeline, and computes per-pixel MSE. Tolerance = 50 to account for JPEG artifacts
in the reference images.

## Algorithm summary

1. RGB → LAB (D65 illuminant, sRGB gamma correction via 2.4 power)
2. Gaussian smoothing with separable [1,2,1] kernel
3. Integral image (summed-area table) of original LAB
4. Per-pixel saliency = squared Euclidean distance in LAB between:
   - pixel's smoothed LAB value
   - mean LAB of symmetric surround region (center at pixel, radius = min distance to nearest edge)
5. Normalize to [0, 255]

## Conventions

- All WGSL in a single `src/shaders.js` file (no separate `.wgsl` files)
- Buffer bindings: binding 0 = params (shared), binding 1 = stage data
- Zero runtime dependencies. Pure ES module.
- Demo uses Vite dev server, no SSR or Node.js support.
