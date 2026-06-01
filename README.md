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

This software is published under the BSD licence 3.0

Copyright (c) 2026, ozcoder
Copyright (c) 2014, Tobias Baldauf
All rights reserved.


# Original author Tobias Baldauf

Web: [www.tobias-baldauf.de](https://www.tobias-baldauf.de)
Mastodon: [@tbaldauf](https://social.tchncs.de/@tbaldauf)

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
 * Neither the name of the author nor the names of contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
