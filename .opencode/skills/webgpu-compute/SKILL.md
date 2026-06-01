---
name: webgpu-compute
description: Write WebGPU compute shader pipelines — adapter/device setup, WGSL shader patterns, buffer management, bind groups, dispatch orchestration, performance optimization, and cleanup.
license: MIT
compatibility: opencode
---

# WebGPU Compute

## Device setup

```js
const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
// Request adapter's full limits to avoid binding size errors on large data:
const device = await adapter.requestDevice({ requiredLimits: adapter.limits });
```

Default `maxStorageBufferBindingSize` is 128 MB. Requesting adapter limits raises it to the GPU's actual capacity (often 1 GB). Always do this if your buffers can exceed 128 MB.

Validate image/data sizes against device limits at runtime with a clear error:

```js
const bufSize = width * height * 16; // vec4<f32>
if (bufSize > device.limits.maxStorageBufferBindingSize) {
  throw new Error(`Buffer too large: ${bufSize} B vs device limit ${device.limits.maxStorageBufferBindingSize} B`);
}
```

## Buffers

Create storage buffers with proper usage flags. Typical patterns:

```js
const buf = {
  data:    device.createBuffer({ size: n * 4,        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
  staging: device.createBuffer({ size: n * 4,        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
  params:  device.createBuffer({ size: 32,           usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
};
```

- `STORAGE` — GPU reads/writes in shaders
- `COPY_DST` — CPU writes via `device.queue.writeBuffer()`
- `COPY_SRC` — GPU copies between buffers (for staging)
- `MAP_READ` — CPU reads back results (only on staging buffers; must be 256-byte aligned)

**Staging buffer pattern for readback:**

```js
device.queue.writeBuffer(srcBuf, 0, srcData);

// ... dispatch compute work ...

encoder.copyBufferToBuffer(resultBuf, 0, stagingBuf, 0, resultBuf.size);
device.queue.submit([encoder.finish()]);

await stagingBuf.mapAsync(GPUMapMode.READ);
const raw = new Uint8Array(stagingBuf.getMappedRange());
const result = new Uint8ClampedArray(raw.length);
result.set(raw);
stagingBuf.unmap();
```

`mapAsync` forces a GPU-CPU synchronization point — minimize these.

## Shaders

Define WGSL as template strings in a single file. Use a `BIND` dictionary object to reuse binding declarations across shaders and keep them consistent:

```js
const BIND = {
  params: `@group(0) @binding(0) var<storage, read> params: Params;`,
  input:  `@group(0) @binding(1) var<storage, read> input: array<u32>;`,
  output: `@group(0) @binding(1) var<storage, read_write> output: array<u32>;`,
};

export const SHADER = `
${STRUCT}
${BIND.params}
${BIND.input}
${BIND.output}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= params.width || id.y >= params.height) { return; }
  // ...
}
`;
```

Key WGSL patterns:
- Use `select(a, b, cond)` instead of `if/else` for simple conditional assignment: `select(0.0, 255.0, val > threshold)` means `cond ? b : a`
- Always bounds-check `global_invocation_id` against image/data dimensions
- Use `@builtin(workgroup_id)` for workgroup-indexed dispatches (segmented scans, per-tile operations)
- Use `@builtin(local_invocation_id)` for thread-indexed work within a workgroup

## Pipelines with auto layout

Use `layout: "auto"` — the driver infers the bind group layout from the WGSL code. This avoids manual `bindGroupLayout` boilerplate. The pipeline compiles the shader module to discover which bindings the shader uses:

```js
const makePipeline = (code, entry) => {
  const mod = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: "auto",
    compute: { module: mod, entryPoint: entry },
  });
};
```

## Bind groups

Use the pipeline's auto-inferred layout to create bind groups. This ensures the bind group layout matches exactly what the shader expects:

```js
const makeBindGroup = (pipeline, ...bindings) => {
  const layout = pipeline.getBindGroupLayout(0);
  return device.createBindGroup({
    layout,
    entries: bindings.map(({ binding, buffer }) => ({
      binding,
      resource: { buffer: buffers[buffer] },
    })),
  });
};
```

Usage: `makeBindGroup(p.foo, {binding:0, buffer:'params'}, {binding:1, buffer:'data'})`

## Dispatch

Compute workgroup dispatch pattern:

```js
function ceilDiv(a, b) { return Math.ceil(a / b); }

const encoder = device.createCommandEncoder();
const pass = encoder.beginComputePass();

pass.setPipeline(pipelines.foo);
pass.setBindGroup(0, bindGroups.foo);
pass.dispatchWorkgroups(ceilDiv(width, 16), ceilDiv(height, 16));

pass.end();
device.queue.submit([encoder.finish()]);
```

Workgroup size choice:
- 16×16 (256 threads) — sweet spot for image-like 2D workloads
- 256×1 — for 1D reduction/scan workloads
- 1×1 — for serial per-row/column work (each thread loops over a segment, parallelism across rows/columns)

## Avoid GPU-CPU roundtrips

Each `mapAsync` (readback) requires waiting for the GPU to finish. Minimize them by:

1. **Compute prefix scans on GPU**, not CPU. Instead of reading intermediate results to JS, computing a prefix sum, and writing back, write a WGSL shader that does the scan in-place on the GPU buffer.
2. **Merge dispatches into fewer submits**. Dispatches within a single command buffer execute sequentially on the GPU with no CPU involvement:
   ```js
   encoder: pass → dispatch A → dispatch B → dispatch C → end pass → submit
   ```
3. Only split submits when you absolutely need CPU-side data (e.g., global min/max for normalization).

## Cleanup

Always destroy GPU resources to prevent memory leaks:

```js
destroy() {
  for (const key of Object.keys(this.buf)) {
    this.buf[key]?.destroy();
  }
  this._device?.destroy();
}
```

## Common pitfalls

- **Buffer binding size exceeded**: The default `maxStorageBufferBindingSize` is 128 MB. A 4K image (3840×2160) with `vec4<f32>` buffers needs ~133 MB per buffer. Always request `adapter.limits`.
- **Binding mismatch**: The number and type of bindings in `createBindGroup` must exactly match what the shader expects. Using `layout: "auto"` + `getBindGroupLayout(0)` ensures consistency.
- **Missing bounds check**: Always check `global_invocation_id` against your data dimensions in WGSL. Workgroups may dispatch beyond the data boundary.
- **Workgroup limits**: `maxComputeWorkgroupCountX/Y/Z` is at least 65535. `maxComputeWorkgroupSizeX/Y/Z` is at least 256. Verify your dispatch dimensions don't exceed these.
- **Buffer alignment**: `MAP_READ` buffers must have size aligned to 256 bytes (though implementations typically handle this).
- **Device lost**: WebGPU devices can be lost. The `device.lost` promise fires. For production, add a handler: `device.lost.then((info) => { /* recreate */ })`.
- **Zero-initialize staging buffers**: `new Float32Array(staging.getMappedRange())` gives zero-initialized memory. If you never write to some elements, they remain 0.
