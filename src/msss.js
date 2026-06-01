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
    const device = await adapter.requestDevice();
    return new MSSS(device);
  }

  async compute(imageData) {
    const { data, width, height } = imageData;
    if (this._pipeline) {
      this._pipeline.destroy();
    }
    this._pipeline = new MSSSPipeline(this._device, width, height);
    return await this._pipeline.run(data);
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
