# gpu-msss

Maximum Symmetric Surround Saliency using WebGPU.

Port of the MSSS algorithm (Achanta & Süsstrunk, ICIP 2010) from CPU to WebGPU compute shaders. Takes a JPEG via drag-and-drop and produces a saliency map.

## Quick start

```
npm install
npm run dev
```

Open `http://localhost:5173/demo/` to use the demo or `http://localhost:5173/test/validate.html` to verify accuracy against the reference CPU implementation.

## Library usage

```js
import { MSSS } from "gpu-msss";

const msss = await MSSS.create();

// Saliency map only
const result = await msss.compute(imageData);
// result is Uint8ClampedArray (RGBA, grayscale saliency map)

// Or binarized output in one call
const bw = await msss.computeBinarized(imageData, 30, 70);
// bw is Uint8ClampedArray (RGBA, black & white)

// Two-step for both outputs
const saliency = await msss.compute(imageData);
const bw2 = await msss.binarize(30, 70);

msss.destroy();
```

## Limitations

- **WebGPU required.** No CPU/software fallback. Requires a browser with WebGPU support (Chrome 113+, Edge 113+, or Firefox Nightly).
- **Single pipeline per `MSSS` instance.** Each `compute()` call destroys and recreates the internal pipeline for the new image dimensions.
- **Image size.** Maximum dimension is 65535 pixels (WebGPU workgroup count limit). In practice, GPU memory is the tighter constraint — each of the four `vec4<f32>` buffers (lab, temp, blurred, integral) uses width×height×16 bytes, plus the u32/f32 buffers (saliency, output, bwOut) use width×height×4 bytes each. A 4K image (3840×2160 ≈ 8.3M pixels) requires ~700 MB total GPU memory across all buffers. 8K (7680×4320) exceeds most consumer GPU budgets.
- **Saliency-only.** The library only computes the MSSS algorithm — no other saliency methods are provided.
- **Binarize vs reference.** The `binarize` shader matches ImageMagick's `level()` + `quantize(2, dither=false)`, which snaps mid-gray pixels at the 50% threshold. This matches `success-meme-baby-salient-2color.jpg` within MSE tolerance but may differ from other thresholding tools.

## Project layout

```
src/
  msss.js       Public API — MSSS class
  pipeline.js   WebGPU compute pipeline orchestration
  shaders.js    All WGSL shaders as template strings
  utils.js      Image decode/encode helpers
demo/
  index.html    Drag-and-drop / file upload UI
  demo.js       Demo controller
test/
  validate.html Comparison page (input, expected, actual, difference)
example/        Reference CPU C++ implementation + test images
```

## Algorithm pipeline (all GPU)

1. RGB → LAB (D65, sRGB gamma)
2. Gaussian blur [1,2,1] separable
3. Integral image (2D prefix sum via parallel scan)
4. Per-pixel saliency (squared LAB distance between smoothed pixel and symmetric surround mean)
5. Normalize to [0, 255]

## License

BSD 3-Clause
