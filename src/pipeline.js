import * as Shaders from "./shaders.js";

const VEC4_STRIDE = 16;
const SEG_WG = 256;

function ceilDiv(a, b) {
  return Math.ceil(a / b);
}

export class MSSSPipeline {
  constructor(device, width, height) {
    this.device = device;
    this.w = width;
    this.h = height;
    this.n = width * height;
    this.numSegX = ceilDiv(width, SEG_WG);
    this.numSegY = ceilDiv(height, SEG_WG);

    this.buf = this._createBuffers();
    this.pipelines = this._createPipelines();
    this.bgs = this._createBindGroups();

    this._writeParams(0);
  }

  // ── buffer creation ────────────────────────────────────────────────

  _createBuffers() {
    const d = this.device;
    const S = GPUBufferUsage;
    const n = this.n;
    const segX = this.numSegX;
    const segY = this.numSegY;
    const w = this.w;
    const h = this.h;

    return {
      input:  d.createBuffer({ size: n * 4,        usage: S.STORAGE | S.COPY_DST }),
      lab:    d.createBuffer({ size: n * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      temp:   d.createBuffer({ size: n * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      blurred: d.createBuffer({ size: n * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      integral: d.createBuffer({ size: n * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      segSumsH: d.createBuffer({ size: segX * h * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      segSumsV: d.createBuffer({ size: w * segY * VEC4_STRIDE, usage: S.STORAGE | S.COPY_SRC | S.COPY_DST }),
      saliency: d.createBuffer({ size: n * 4, usage: S.STORAGE | S.COPY_SRC }),
      maxVals:  d.createBuffer({ size: ceilDiv(n, SEG_WG) * 8, usage: S.STORAGE | S.COPY_SRC }),
      output:   d.createBuffer({ size: n * 4, usage: S.STORAGE | S.COPY_SRC }),
      bwOut:    d.createBuffer({ size: n * 4, usage: S.STORAGE | S.COPY_SRC }),
      params:   d.createBuffer({ size: 40, usage: S.STORAGE | S.COPY_DST }),

      stagingMax:  d.createBuffer({ size: ceilDiv(n, SEG_WG) * 8, usage: S.MAP_READ | S.COPY_DST }),
      stagingOut:  d.createBuffer({ size: n * 4, usage: S.MAP_READ | S.COPY_DST }),
      stagingBW:   d.createBuffer({ size: n * 4, usage: S.MAP_READ | S.COPY_DST }),
    };
  }

  // ── compute pipelines ──────────────────────────────────────────────

  _createPipelines() {
    const d = this.device;
    const make = (code, entry, wgs) => {
      const mod = d.createShaderModule({ code });
      return d.createComputePipeline({
        layout: "auto",
        compute: { module: mod, entryPoint: entry },
      });
    };

    return {
      rgb2lab:      make(Shaders.RGB2LAB,      "rgb2lab",      [16, 16, 1]),
      gaussianX:    make(Shaders.GAUSSIAN_X,   "gaussianX",    [16, 16, 1]),
      gaussianY:    make(Shaders.GAUSSIAN_Y,   "gaussianY",    [16, 16, 1]),
      integralH:    make(Shaders.INTEGRAL_H,   "integralH",    [SEG_WG, 1, 1]),
      integralHFix: make(Shaders.INTEGRAL_H_FIXUP, "integralHFixup", [SEG_WG, 1, 1]),
      integralV:    make(Shaders.INTEGRAL_V,   "integralV",    [1, SEG_WG, 1]),
      integralVFix: make(Shaders.INTEGRAL_V_FIXUP, "integralVFixup", [1, SEG_WG, 1]),
      saliency:     make(Shaders.SALIENCY,     "computeSaliency", [16, 16, 1]),
      reduceMax:    make(Shaders.REDUCE_MAX,   "reduceMax",    [SEG_WG, 1, 1]),
      normalize:    make(Shaders.NORMALIZE,    "normalize",    [16, 16, 1]),
      binarize:     make(Shaders.BINARIZE,     "binarize",     [16, 16, 1]),
    };
  }

  // ── bind groups ────────────────────────────────────────────────────

  _createBindGroups() {
    const d = this.device;
    const b = this.buf;
    const p = this.pipelines;

    const mk = (pipe, ...bindings) => {
      const layout = pipe.getBindGroupLayout(0);
      return d.createBindGroup({
        layout,
        entries: bindings.map(({ binding, name }) => ({
          binding,
          resource: { buffer: b[name] },
        })),
      });
    };

    return {
      rgb2lab:      mk(p.rgb2lab,      {binding:0,name:'params'}, {binding:1,name:'input'},    {binding:2,name:'lab'}),
      gaussianX:    mk(p.gaussianX,    {binding:0,name:'params'}, {binding:1,name:'lab'},      {binding:2,name:'temp'}),
      gaussianY:    mk(p.gaussianY,    {binding:0,name:'params'}, {binding:1,name:'temp'},     {binding:2,name:'blurred'}),
      integralH:    mk(p.integralH,    {binding:0,name:'params'}, {binding:1,name:'lab'},      {binding:2,name:'integral'}, {binding:3,name:'segSumsH'}),
      integralHFix: mk(p.integralHFix, {binding:0,name:'params'}, {binding:1,name:'integral'}, {binding:2,name:'segSumsH'}),
      integralV:    mk(p.integralV,    {binding:0,name:'params'}, {binding:1,name:'integral'}, {binding:2,name:'segSumsV'}),
      integralVFix: mk(p.integralVFix, {binding:0,name:'params'}, {binding:1,name:'integral'}, {binding:2,name:'segSumsV'}),
      saliency:     mk(p.saliency,     {binding:0,name:'params'}, {binding:1,name:'blurred'},   {binding:2,name:'integral'}, {binding:3,name:'saliency'}),
      reduceMax:    mk(p.reduceMax,    {binding:0,name:'params'}, {binding:1,name:'saliency'}, {binding:2,name:'maxVals'}),
      normalize:    mk(p.normalize,    {binding:0,name:'params'}, {binding:1,name:'saliency'}, {binding:2,name:'output'}),
      binarize:     mk(p.binarize,     {binding:0,name:'params'}, {binding:1,name:'output'},    {binding:2,name:'bwOut'}),
    };
  }

  // ── params write ───────────────────────────────────────────────────

  _writeParams(maxVal, minVal = 0, thresholdLow = 0, thresholdHigh = 0) {
    const buf = new ArrayBuffer(40);
    const dv = new DataView(buf);
    dv.setUint32(0, this.w, true);
    dv.setUint32(4, this.h, true);
    dv.setFloat32(8, maxVal, true);
    dv.setFloat32(12, minVal, true);
    dv.setUint32(16, this.numSegX, true);
    dv.setUint32(20, this.numSegY, true);
    dv.setFloat32(24, thresholdLow, true);
    dv.setFloat32(28, thresholdHigh, true);
    this.device.queue.writeBuffer(this.buf.params, 0, buf);
  }

  // ── helpers ────────────────────────────────────────────────────────

  _makeEncoder() {
    this._encoder = this.device.createCommandEncoder();
  }

  _makePass() {
    this._pass = this._encoder.beginComputePass();
  }

  _endPass() {
    this._pass.end();
    this._pass = null;
  }

  _dispatch(pipeKey, x, y, z = 1) {
    this._pass.setPipeline(this.pipelines[pipeKey]);
    this._pass.setBindGroup(0, this.bgs[pipeKey]);
    this._pass.dispatchWorkgroups(x, y, z);
  }

  _submitAndNew() {
    this.device.queue.submit([this._encoder.finish()]);
    this._encoder = this.device.createCommandEncoder();
  }

  _finish() {
    this.device.queue.submit([this._encoder.finish()]);
    this._encoder = null;
  }

  // ── main run ───────────────────────────────────────────────────────

  async run(pixels) {
    const d = this.device;

    const u32 = new Uint32Array(pixels.buffer);
    d.queue.writeBuffer(this.buf.input, 0, u32);

    // ── 1–4: rgb2lab → gaussianX → gaussianY → integralH ───────────
    this._makeEncoder();
    this._makePass();
    this._dispatch("rgb2lab",   ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    this._dispatch("gaussianX", ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    this._dispatch("gaussianY", ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    this._dispatch("integralH", this.numSegX, this.h);
    this._endPass();
    this._submitAndNew();
    await this._readSegSums("H");

    // ── 5: integralHFix ──────────────────────────────────────────────
    this._makePass();
    this._dispatch("integralHFix", this.numSegX, this.h);
    this._endPass();
    this._submitAndNew();

    // ── 6: integralV ─────────────────────────────────────────────────
    this._makePass();
    this._dispatch("integralV",  this.w, this.numSegY);
    this._endPass();
    this._submitAndNew();
    await this._readSegSums("V");

    // ── 7–9: integralVFix → saliency → reduceMax ─────────────────────
    this._makePass();
    this._dispatch("integralVFix", this.w, this.numSegY);
    this._dispatch("saliency",    ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    const numMaxWG = ceilDiv(this.n, SEG_WG);
    this._dispatch("reduceMax",   numMaxWG);
    this._endPass();
    this._encoder.copyBufferToBuffer(this.buf.maxVals, 0, this.buf.stagingMax, 0, numMaxWG * 8);
    this._finish();

    const { minVal, maxVal } = await this._readMax(numMaxWG);
    this._writeParams(Math.max(maxVal, 1e-10), minVal);

    // ── 9: normalize ─────────────────────────────────────────────────
    this._makeEncoder();
    this._makePass();
    this._dispatch("normalize", ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    this._endPass();
    this._encoder.copyBufferToBuffer(this.buf.output, 0, this.buf.stagingOut, 0, this.n * 4);
    this._finish();

    return await this._readOutput();
  }

  // ── segment-sum readback (CPU-side prefix for fixup) ───────────────

  async _readSegSums(dir) {
    const d = this.device;
    const isH = dir === "H";
    const srcBuf = isH ? this.buf.segSumsH : this.buf.segSumsV;
    const staging = d.createBuffer({
      size: srcBuf.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(srcBuf, 0, staging, 0, srcBuf.size);
    d.queue.submit([enc.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Float32Array(staging.getMappedRange());
    const nChunks  = isH ? this.numSegX * this.h : this.w * this.numSegY;
    const outBuf   = isH ? this.buf.segSumsH : this.buf.segSumsV;
    const segStride = isH ? this.numSegX : this.numSegY;
    const E = 4; // vec4<f32> stride = 16 bytes = 4 floats

    // Replace segment totals with cumulative offsets:
    // offset[seg] = sum of totals for segments 0..seg-1 in the same row/column.
    const prefix = new Float32Array(nChunks * E);
    for (let idx = 0; idx < nChunks; idx++) {
      const segIdx = idx % segStride;
      if (segIdx === 0) {
        prefix[idx * E] = prefix[idx * E + 1] = prefix[idx * E + 2] = 0;
      } else {
        const prev = idx - 1;
        prefix[idx * E]     = prefix[prev * E]     + raw[prev * E];
        prefix[idx * E + 1] = prefix[prev * E + 1] + raw[prev * E + 1];
        prefix[idx * E + 2] = prefix[prev * E + 2] + raw[prev * E + 2];
      }
    }
    d.queue.writeBuffer(outBuf, 0, prefix.buffer);
    staging.unmap();
    staging.destroy();
  }

  // ── max-value readback ─────────────────────────────────────────────

  async _readMax(numWG) {
    const staging = this.buf.stagingMax;
    await staging.mapAsync(GPUMapMode.READ);
    const vals = new Float32Array(staging.getMappedRange());
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < numWG; i++) {
      const lo = vals[i * 2];
      const hi = vals[i * 2 + 1];
      if (!isNaN(lo) && lo < mn) mn = lo;
      if (!isNaN(hi) && hi > mx) mx = hi;
    }
    staging.unmap();
    return { minVal: mn, maxVal: mx };
  }

  // ── output readback ────────────────────────────────────────────────

  async _readOutput() {
    const staging = this.buf.stagingOut;
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange());
    const result = new Uint8ClampedArray(raw.length);
    result.set(raw);
    staging.unmap();
    return result;
  }

  // ── binarize ───────────────────────────────────────────────────────

  async binarize(thresholdLow, thresholdHigh) {
    this._writeParams(0, 0, thresholdLow, thresholdHigh);

    this._makeEncoder();
    this._makePass();
    this._dispatch("binarize", ceilDiv(this.w, 16), ceilDiv(this.h, 16));
    this._endPass();
    this._encoder.copyBufferToBuffer(this.buf.bwOut, 0, this.buf.stagingBW, 0, this.n * 4);
    this._finish();

    const staging = this.buf.stagingBW;
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange());
    const result = new Uint8ClampedArray(raw.length);
    result.set(raw);
    staging.unmap();
    return result;
  }

  // ── cleanup ────────────────────────────────────────────────────────

  destroy() {
    for (const key of Object.keys(this.buf)) {
      this.buf[key]?.destroy();
    }
  }
}
