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
const result = await msss.compute(imageData);
// result is Uint8ClampedArray (RGBA, grayscale saliency map)
msss.destroy();
```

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
