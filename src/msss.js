import { MSSSPipeline } from "./pipeline.js";

export class MSSS {
  constructor(device) {
    this._device = device;
    this._pipeline = null;
  }

  static async create() {
    if (!navigator.gpu) {
      throw new Error("WebGPU not available (navigator.gpu is undefined)");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("No WebGPU adapter found");
    }
    const device = await adapter.requestDevice({
      requiredLimits: adapter.limits,
    });
    return new MSSS(device);
  }

  async compute(imageData) {
    const { data, width, height } = imageData;
    const vec4Size = width * height * 16;
    const limit = this._device.limits.maxStorageBufferBindingSize;
    if (vec4Size > limit) {
      throw new Error(
        `Image too large (${width}×${height}). Each vec4<f32> buffer needs ` +
        `${(vec4Size / 1e6).toFixed(0)} MB but device limit is ` +
        `${(limit / 1e6).toFixed(0)} MB.`
      );
    }
    if (this._pipeline) {
      this._pipeline.destroy();
    }
    this._pipeline = new MSSSPipeline(this._device, width, height);
    return await this._pipeline.run(data);
  }

  async computeBinarized(imageData, thresholdLow = 12.5, thresholdHigh = 75) {
    await this.compute(imageData);
    return await this.binarize(thresholdLow, thresholdHigh);
  }

  async binarize(thresholdLow, thresholdHigh) {
    if (!this._pipeline) throw new Error("No pipeline — run compute() first");
    return await this._pipeline.binarize(thresholdLow, thresholdHigh);
  }

  destroy() {
    if (this._pipeline) {
      this._pipeline.destroy();
      this._pipeline = null;
    }
    this._device?.destroy();
  }
}
