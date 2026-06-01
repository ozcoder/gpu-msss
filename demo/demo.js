import { MSSS } from "../src/msss.js";
import { imageDataFromFile, renderSaliency, downloadCanvas } from "../src/utils.js";

const drop = document.getElementById("drop");
const fileInput = drop.querySelector("input");
const status = document.getElementById("status");
const panelInput = document.getElementById("panel-input");
const panelOutput = document.getElementById("panel-output");
const panelBw = document.getElementById("panel-bw");
const downloadBtn = document.getElementById("download");
const downloadBwBtn = document.getElementById("download-bw");
const bwSection = document.getElementById("bw-section");
const runBwBtn = document.getElementById("run-bw");
const threshLow = document.getElementById("thresh-low");
const threshHigh = document.getElementById("thresh-high");

let msss = null;
let lastOutput = null;
let lastBwCanvas = null;
let imageW = 0, imageH = 0;

// ── init WebGPU ──────────────────────────────────────────────────────

async function init() {
  try {
    msss = await MSSS.create();
    status.textContent = "WebGPU ready — drop an image";
  } catch (e) {
    status.textContent = "WebGPU not available: " + e.message;
    status.style.color = "#f55";
    console.error("MSSS.create() failed:", e);
  }
}
init();

// ── drag & drop ──────────────────────────────────────────────────────

drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("dragover");
});
drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) process(file);
});
drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) process(fileInput.files[0]);
});

// ── process ──────────────────────────────────────────────────────────

async function process(file) {
  status.textContent = "Loading image…";
  let imageData;
  try {
    imageData = await imageDataFromFile(file);
  } catch {
    status.textContent = "Failed to decode image";
    return;
  }

  status.textContent = `Computing saliency (${imageData.width}×${imageData.height})…`;

  if (!msss) {
    status.textContent = "WebGPU not initialized — retrying…";
    try {
      msss = await MSSS.create();
    } catch (e) {
      status.textContent = "WebGPU unavailable: " + e.message;
      console.error("MSSS.create() failed on retry:", e);
      return;
    }
  }

  const t0 = performance.now();
  let output;
  try {
    output = await msss.compute(imageData);
  } catch (e) {
    status.textContent = "Error: " + e.message;
    console.error(e);
    return;
  }
  const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
  status.textContent = `Done in ${elapsed}s`;

  imageW = imageData.width;
  imageH = imageData.height;

  // Show input
  let oldImg = panelInput.querySelector("img");
  if (!oldImg) {
    oldImg = document.createElement("img");
    panelInput.prepend(oldImg);
  }
  oldImg.src = URL.createObjectURL(file);
  oldImg.style.maxWidth = "100%";

  // Show output
  let oldCanvas = panelOutput.querySelector("canvas");
  if (!oldCanvas) {
    oldCanvas = document.createElement("canvas");
    panelOutput.prepend(oldCanvas);
  }
  renderSaliency(oldCanvas, output, imageW, imageH);

  lastOutput = { canvas: oldCanvas, filename: file.name.replace(/\.[^.]+$/, "") + "-salient.png" };
  lastBwCanvas = null;
  downloadBtn.style.display = "inline-block";
  bwSection.classList.add("visible");
  downloadBwBtn.style.display = "none";
}

// ── download saliency ────────────────────────────────────────────────

downloadBtn.addEventListener("click", () => {
  if (lastOutput) downloadCanvas(lastOutput.canvas, lastOutput.filename);
});

// ── binarize ─────────────────────────────────────────────────────────

runBwBtn.addEventListener("click", async () => {
  if (!msss) return;
  const low = parseFloat(threshLow.value);
  const high = parseFloat(threshHigh.value);
  if (isNaN(low) || isNaN(high)) return;
  status.textContent = "Binarizing…";
  let bwOutput;
  try {
    bwOutput = await msss.binarize(low, high);
  } catch (e) {
    status.textContent = "Binarize error: " + e.message;
    console.error(e);
    return;
  }
  status.textContent = "B&W ready";

  let bwCanvas = panelBw.querySelector("canvas");
  if (!bwCanvas) {
    bwCanvas = document.createElement("canvas");
    panelBw.prepend(bwCanvas);
  }
  renderSaliency(bwCanvas, bwOutput, imageW, imageH);
  lastBwCanvas = bwCanvas;
  downloadBwBtn.style.display = "inline-block";
});

downloadBwBtn.addEventListener("click", () => {
  if (lastBwCanvas) downloadCanvas(lastBwCanvas, "bw.png");
});
