const STRUCT = `
struct Params {
  width: u32,
  height: u32,
  maxVal: f32,
  minVal: f32,
  numSegX: u32,
  numSegY: u32,
  thresholdLow: f32,
  thresholdHigh: f32,
};
`;

const BIND = {
  params:    `@group(0) @binding(0) var<storage, read> params: Params;`,
  input:     `@group(0) @binding(1) var<storage, read> input: array<u32>;`,
  lab:       `@group(0) @binding(1) var<storage, read> lab: array<vec4<f32>>;`,
  lab_rw:    `@group(0) @binding(1) var<storage, read_write> lab: array<vec4<f32>>;`,
  temp:      `@group(0) @binding(1) var<storage, read> temp: array<vec4<f32>>;`,
  temp_rw:   `@group(0) @binding(1) var<storage, read_write> temp: array<vec4<f32>>;`,
  blurred:    `@group(0) @binding(1) var<storage, read> blurred: array<vec4<f32>>;`,
  blurred_rw: `@group(0) @binding(1) var<storage, read_write> blurred: array<vec4<f32>>;`,
  integral_rw: `@group(0) @binding(1) var<storage, read_write> integral: array<vec4<f32>>;`,
  integral:  `@group(0) @binding(1) var<storage, read> integral: array<vec4<f32>>;`,
  segH:   `@group(0) @binding(2) var<storage, read> segSumsH: array<vec4<f32>>;`,
  segH_rw:`@group(0) @binding(2) var<storage, read_write> segSumsH: array<vec4<f32>>;`,
  segV:   `@group(0) @binding(2) var<storage, read> segSumsV: array<vec4<f32>>;`,
  segV_rw:`@group(0) @binding(2) var<storage, read_write> segSumsV: array<vec4<f32>>;`,
  sal:       `@group(0) @binding(1) var<storage, read_write> saliency: array<f32>;`,
  maxVals:   `@group(0) @binding(1) var<storage, read_write> maxVals: array<f32>;`,
  out:       `@group(0) @binding(1) var<storage, read_write> output: array<u32>;`,

  // binding 2
  lab2_rw:    `@group(0) @binding(2) var<storage, read_write> lab: array<vec4<f32>>;`,
  temp2_rw:   `@group(0) @binding(2) var<storage, read_write> temp: array<vec4<f32>>;`,
  blurred2_rw: `@group(0) @binding(2) var<storage, read_write> blurred: array<vec4<f32>>;`,
  integral2_rw: `@group(0) @binding(2) var<storage, read_write> integral: array<vec4<f32>>;`,
  integral2:  `@group(0) @binding(2) var<storage, read> integral: array<vec4<f32>>;`,
  sal2:       `@group(0) @binding(2) var<storage, read_write> saliency: array<f32>;`,
  maxVals2:   `@group(0) @binding(2) var<storage, read_write> maxVals: array<vec2<f32>>;`,
  out2:       `@group(0) @binding(2) var<storage, read_write> output: array<u32>;`,

  // binding 3
  integral3_rw: `@group(0) @binding(3) var<storage, read_write> integral: array<vec4<f32>>;`,
  segH3_rw:   `@group(0) @binding(3) var<storage, read_write> segSumsH: array<vec4<f32>>;`,
  sal3:       `@group(0) @binding(3) var<storage, read_write> saliency: array<f32>;`,

  // binarize (same layout: 0=params, 1=read input, 2=write output)
  out_r:      `@group(0) @binding(1) var<storage, read> output: array<u32>;`,
  bwOut_rw:   `@group(0) @binding(2) var<storage, read_write> bwOut: array<u32>;`,

  // segment-scan shaders: binding 1 = segSums read_write
  segH_scan_rw: `@group(0) @binding(1) var<storage, read_write> segSumsH: array<vec4<f32>>;`,
  segV_scan_rw: `@group(0) @binding(1) var<storage, read_write> segSumsV: array<vec4<f32>>;`,
};

export const RGB2LAB = `
${STRUCT}
${BIND.params}
${BIND.input}
${BIND.lab2_rw}

@compute @workgroup_size(16, 16)
fn rgb2lab(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let idx = y * params.width + x;
  let rgba = input[idx];
  let r8 =  rgba        & 0xFFu;
  let g8 = (rgba >> 8u)  & 0xFFu;
  let b8 = (rgba >> 16u) & 0xFFu;

  let R = f32(r8) / 255.0;
  let G = f32(g8) / 255.0;
  let B = f32(b8) / 255.0;

  let r = select(pow((R + 0.055) / 1.055, 2.4), R / 12.92, R <= 0.04045);
  let g = select(pow((G + 0.055) / 1.055, 2.4), G / 12.92, G <= 0.04045);
  let b = select(pow((B + 0.055) / 1.055, 2.4), B / 12.92, B <= 0.04045);

  let X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375;
  let Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
  let Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041;

  let epsilon = 0.008856;
  let kappa   = 903.3;
  let Xr = 0.950456;
  let Yr = 1.0;
  let Zr = 1.088754;

  let xr = X / Xr;
  let yr = Y / Yr;
  let zr = Z / Zr;

  let fx = select(pow(xr, 1.0 / 3.0), (kappa * xr + 16.0) / 116.0, xr <= epsilon);
  let fy = select(pow(yr, 1.0 / 3.0), (kappa * yr + 16.0) / 116.0, yr <= epsilon);
  let fz = select(pow(zr, 1.0 / 3.0), (kappa * zr + 16.0) / 116.0, zr <= epsilon);

  lab[idx] = vec4(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz), 0.0);
}
`;

export const GAUSSIAN_X = `
${STRUCT}
${BIND.params}
${BIND.lab}
${BIND.temp2_rw}

@compute @workgroup_size(16, 16)
fn gaussianX(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let stride = params.width;
  let idx = y * stride + x;

  var sum = lab[idx] * 2.0;
  var ksum = 2.0;
  if (x > 0u) {
    sum += lab[idx - 1u];
    ksum += 1.0;
  }
  if (x + 1u < params.width) {
    sum += lab[idx + 1u];
    ksum += 1.0;
  }
  temp[idx] = sum / ksum;
}
`;

export const GAUSSIAN_Y = `
${STRUCT}
${BIND.params}
${BIND.temp}
${BIND.blurred2_rw}

@compute @workgroup_size(16, 16)
fn gaussianY(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let stride = params.width;
  let idx = y * stride + x;

  var sum = temp[idx] * 2.0;
  var ksum = 2.0;
  if (y > 0u) {
    sum += temp[(y - 1u) * stride + x];
    ksum += 1.0;
  }
  if (y + 1u < params.height) {
    sum += temp[(y + 1u) * stride + x];
    ksum += 1.0;
  }
  blurred[idx] = sum / ksum;
}
`;

// ── Integral image: horizontal prefix scan ──────────────────────────

export const INTEGRAL_H = `
${STRUCT}
${BIND.params}
${BIND.lab}
${BIND.integral2_rw}
${BIND.segH3_rw}

@compute @workgroup_size(1, 1)
fn integralH(@builtin(workgroup_id) wg: vec3<u32>) {
  let row = wg.y;
  let seg = wg.x;
  let segStart = seg * 256u;
  let segEnd   = min(segStart + 256u, params.width);
  let segLen   = segEnd - segStart;

  var sum = vec4(0.0);
  for (var i = 0u; i < segLen; i++) {
    sum += lab[row * params.width + segStart + i];
    integral[row * params.width + segStart + i] = sum;
  }
  segSumsH[row * params.numSegX + seg] = sum;
}
`;

export const INTEGRAL_H_FIXUP = `
${STRUCT}
${BIND.params}
${BIND.integral_rw}
${BIND.segH}

@compute @workgroup_size(256, 1)
fn integralHFixup(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let row = wg.y;
  let seg = wg.x;
  let segStart = seg * 256u;
  let segEnd   = min(segStart + 256u, params.width);
  let segLen   = segEnd - segStart;

  let offset = segSumsH[row * params.numSegX + seg];
  for (var i = lid.x; i < segLen; i += 256u) {
    integral[row * params.width + segStart + i] += offset;
  }
}
`;

export const INTEGRAL_V = `
${STRUCT}
${BIND.params}
${BIND.integral_rw}
${BIND.segV_rw}

@compute @workgroup_size(1, 1)
fn integralV(@builtin(workgroup_id) wg: vec3<u32>) {
  let col = wg.x;
  let seg = wg.y;
  let segStart = seg * 256u;
  let segEnd   = min(segStart + 256u, params.height);
  let segLen   = segEnd - segStart;

  var sum = vec4(0.0);
  for (var i = 0u; i < segLen; i++) {
    sum += integral[(segStart + i) * params.width + col];
    integral[(segStart + i) * params.width + col] = sum;
  }
  segSumsV[col * params.numSegY + seg] = sum;
}
`;

export const INTEGRAL_V_FIXUP = `
${STRUCT}
${BIND.params}
${BIND.integral_rw}
${BIND.segV}

@compute @workgroup_size(1, 256)
fn integralVFixup(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let col = wg.x;
  let seg = wg.y;
  let segStart = seg * 256u;
  let segEnd   = min(segStart + 256u, params.height);
  let segLen   = segEnd - segStart;

  let offset = segSumsV[col * params.numSegY + seg];
  for (var i = lid.y; i < segLen; i += 256u) {
    integral[(segStart + i) * params.width + col] += offset;
  }
}
`;

// ── Segment-sum exclusive prefix scan (GPU, replaces CPU readback) ─

export const SEG_SCAN_H = `
${STRUCT}
${BIND.params}
${BIND.segH_scan_rw}

@compute @workgroup_size(1, 1)
fn segScanH(@builtin(workgroup_id) wg: vec3<u32>) {
  let row = wg.y;
  let segCount = params.numSegX;
  let base = row * segCount;
  var running = vec4(0.0);
  for (var i = 0u; i < segCount; i++) {
    let tmp = segSumsH[base + i];
    segSumsH[base + i] = running;
    running += tmp;
  }
}
`;

export const SEG_SCAN_V = `
${STRUCT}
${BIND.params}
${BIND.segV_scan_rw}

@compute @workgroup_size(1, 1)
fn segScanV(@builtin(workgroup_id) wg: vec3<u32>) {
  let col = wg.x;
  let segCount = params.numSegY;
  let base = col * segCount;
  var running = vec4(0.0);
  for (var i = 0u; i < segCount; i++) {
    let tmp = segSumsV[base + i];
    segSumsV[base + i] = running;
    running += tmp;
  }
}
`;

// ── Saliency computation ──────────────────────────────────────────

export const SALIENCY = `
${STRUCT}
${BIND.params}
${BIND.blurred}
${BIND.integral2}
${BIND.sal3}

fn getIntegralSum(x1: u32, y1: u32, x2: u32, y2: u32) -> vec4<f32> {
  let stride = params.width;
  let a = integral[y2 * stride + x2];
  let b = select(vec4(0.0), integral[y2 * stride + x1 - 1u], x1 > 0u);
  let c = select(vec4(0.0), integral[(y1 - 1u) * stride + x2], y1 > 0u);
  let d = select(vec4(0.0), integral[(y1 - 1u) * stride + x1 - 1u], x1 > 0u && y1 > 0u);
  return a - b - c + d;
}

@compute @workgroup_size(16, 16)
fn computeSaliency(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let idx = y * params.width + x;

  let xoff = min(x, params.width  - x);
  let yoff = min(y, params.height - y);
  let x1 = x - xoff;
  let x2 = min(x + xoff, params.width  - 1u);
  let y1 = y - yoff;
  let y2 = min(y + yoff, params.height - 1u);

  let area = f32((x2 - x1 + 1u) * (y2 - y1 + 1u));
  let meanLab = getIntegralSum(x1, y1, x2, y2) / area;
  let pixLab  = blurred[idx];
  let diff    = meanLab - pixLab;
  saliency[idx] = dot(diff, diff);
}
`;

// ── Reduction: per-workgroup min + max ────────────────────────────

export const REDUCE_MAX = `
${STRUCT}
${BIND.params}
${BIND.sal}
${BIND.maxVals2}

var<workgroup> shMin: array<f32, 256>;
var<workgroup> shMax: array<f32, 256>;

@compute @workgroup_size(256)
fn reduceMax(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
  let total = params.width * params.height;
  let idx = id.x;
  if (idx < total) {
    let v = saliency[idx];
    shMin[lid.x] = v;
    shMax[lid.x] = v;
  } else {
    shMin[lid.x] = 1.0e30;
    shMax[lid.x] = -1.0;
  }
  workgroupBarrier();

  for (var d = 128u; d > 0u; d /= 2u) {
    if (lid.x < d) {
      shMin[lid.x] = min(shMin[lid.x], shMin[lid.x + d]);
      shMax[lid.x] = max(shMax[lid.x], shMax[lid.x + d]);
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    maxVals[wg.x] = vec2(shMin[0], shMax[0]);
  }
}
`;

// ── Normalize & pack output ────────────────────────────────────────

export const NORMALIZE = `
${STRUCT}
${BIND.params}
${BIND.sal}
${BIND.out2}

@compute @workgroup_size(16, 16)
fn normalize(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let idx = y * params.width + x;
  let range = params.maxVal - params.minVal;
  let s = select(0.0, (saliency[idx] - params.minVal) / range, range > 0.0);
  let clamped = clamp(s * 255.0, 0.0, 255.0);
  let val = u32(clamped);
  output[idx] = val | (val << 8u) | (val << 16u) | (255u << 24u);
}
`;

// ── Binarize from normalized output ────────────────────────────────

export const BINARIZE = `
${STRUCT}
${BIND.params}
${BIND.out_r}
${BIND.bwOut_rw}

@compute @workgroup_size(16, 16)
fn binarize(@builtin(global_invocation_id) id: vec3<u32>) {
  let x = id.x;
  let y = id.y;
  if (x >= params.width || y >= params.height) { return; }

  let idx = y * params.width + x;
  let rgba = output[idx];
  let gray = f32(rgba & 0xFFu);

  let tLow  = params.thresholdLow  / 100.0 * 255.0;
  let tHigh = params.thresholdHigh / 100.0 * 255.0;
  let range = tHigh - tLow;

  var bw: f32;
  if (range <= 0.0) {
    bw = select(0.0, 255.0, gray > tLow);
  } else if (gray <= tLow) {
    bw = 0.0;
  } else if (gray >= tHigh) {
    bw = 255.0;
  } else {
    bw = (gray - tLow) / range * 255.0;
  }

  // quantize to 2 colors (black/white)
  bw = select(0.0, 255.0, bw >= 128.0);

  let val = u32(bw);
  bwOut[idx] = val | (val << 8u) | (val << 16u) | (255u << 24u);
}
`;
