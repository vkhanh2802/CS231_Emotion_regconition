import { hog, cellHist, knnVote, toGray } from "./hog.js";

// Index order of emotion/labels.py EMOTIONS
const EMOTIONS = ["Tức giận", "Ghê tởm", "Sợ hãi", "Vui vẻ", "Bình thường", "Buồn", "Ngạc nhiên"];
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

const MODELS = {
  knn: { name: "KNN + HOG", short: "KNN + HOG", how: "tỉ lệ phiếu của 15 láng giềng gần nhất trong tập huấn luyện" },
  cnn: { name: "CNN tự thiết kế", short: "CNN", how: "softmax của bảy điểm số đầu ra" },
  resnet18: { name: "ResNet-18", short: "ResNet-18", how: "softmax của bảy điểm số đầu ra" },
};

const $ = (id) => document.getElementById(id);
const view = $("view"), note = $("note");
const cropRgb = $("crop-rgb"), cropGray = $("crop-gray");
let hasFace = false;
let busy = Promise.resolve();

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

function say(text, warn = false) { note.textContent = text; note.classList.toggle("warn", warn); }
const selected = () => document.querySelector('input[name="model"]:checked').value;

// ---------- loading (cached promises) ----------
const cache = {};
function once(key, fn) { return (cache[key] ??= fn().catch((e) => { delete cache[key]; throw e; })); }

const detector = () => once("face", async () => {
  const v = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
  const files = await v.FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  return v.FaceDetector.createFromOptions(files, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite" },
    runningMode: "IMAGE", minDetectionConfidence: 0.4,
  });
});

// ORT wasm does not like two sessions being created at once
let creating = Promise.resolve();
const session = (key) => once(key, () => {
  const s = creating.then(() => ort.InferenceSession.create(`models/${key}.onnx`, { executionProviders: ["wasm"] }));
  creating = s.catch(() => {});
  return s.then((v) => (ready.add(key), v));
});
const ready = new Set();

const knnData = () => once("knnData", async () => {
  const get = async (f) => { const r = await fetch(`models/${f}`); if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`); return r; };
  const meta = await (await get("knn_hog.json")).json();
  const [bank, labels] = await Promise.all(["knn_hog_bank.u8", "knn_hog_labels.u8"].map(async (f) => new Uint8Array(await (await get(f)).arrayBuffer())));
  if (bank.length !== meta.n * meta.dim || labels.length !== meta.n) throw new Error("dữ liệu KNN bị thiếu");
  ready.add("knn");
  return { meta, bank, labels };
});

// ---------- inference ----------
function softmax(a) { const m = Math.max(...a); const e = a.map((x) => Math.exp(x - m)); const s = e.reduce((p, q) => p + q, 0); return e.map((x) => x / s); }

async function runDeep(key) {
  const sess = await session(key);
  const { data } = cropRgb.getContext("2d").getImageData(0, 0, 112, 112);
  const n = 112 * 112, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) x[c * n + i] = (data[4 * i + c] / 255 - MEAN[c]) / STD[c];
  const out = await sess.run({ input: new ort.Tensor("float32", x, [1, 3, 112, 112]) });
  return softmax(Array.from(out.logits.data));
}

async function runKnn() {
  const { meta, bank, labels } = await knnData();
  const { data } = cropGray.getContext("2d").getImageData(0, 0, 64, 64);
  const g = toGray(data, 64 * 64);
  const { probs, best } = knnVote(hog(g, 64, 64), bank, labels, meta.dim, meta.k);
  probs[best] += 1e-9; // vote ties: let argmax pick knn.py's winner (smaller distance sum)
  return probs;
}

const run = (key) => (key === "knn" ? runKnn() : runDeep(key));

// ---------- rendering ----------
const pct = (p) => `${(p * 100).toFixed(1).replace(".", ",")}%`;
const argmax = (a) => a.indexOf(Math.max(...a));
const KEYS = Object.keys(MODELS);
// SVG units are CSS pixels so text keeps its size on narrow screens
const plotWidth = () => Math.max(280, ($("plot").clientWidth || 560) - 24);

function barPlot(probs) {
  const W = plotWidth(), L = W < 420 ? 84 : 104, R = W < 420 ? 52 : 60, T = 6, RH = 30, PW = W - L - R, H = T + 7 * RH + 30;
  const top = probs ? argmax(probs) : -1;
  const label = probs ? `Phân bố xác suất, cao nhất là ${EMOTIONS[top]} với ${pct(probs[top])}` : "Biểu đồ xác suất, chưa có dữ liệu";
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    const x = L + PW * t;
    s += `<line class="${t === 0 ? "axis" : "grid-line"}" x1="${x}" x2="${x}" y1="${T}" y2="${T + 7 * RH}"/>`;
    s += `<text class="tick" x="${x}" y="${H - 8}" text-anchor="middle">${t * 100}%</text>`;
  }
  EMOTIONS.forEach((name, i) => {
    const y = T + i * RH, t = i === top ? " top" : "", p = probs ? probs[i] : null;
    s += `<text class="lab${t}" x="${L - 10}" y="${y + RH / 2 + 4.5}" text-anchor="end">${name}</text>`;
    if (p === null) { s += `<text class="val" x="${L + 8}" y="${y + RH / 2 + 4.5}">—</text>`; return; }
    s += `<rect class="bar${t}" x="${L}" y="${y + 6}" width="${PW * p}" height="${RH - 12}"/>`;
    s += `<text class="val${t}" x="${L + PW * p + 8}" y="${y + RH / 2 + 4.5}">${pct(p)}</text>`;
  });
  return s + "</svg>";
}

function heatPlot(results) {
  const W = plotWidth(), L = W < 420 ? 84 : 104, T = 40, RH = 32, CW = (W - L - 2) / 3, H = T + 7 * RH + 6;
  const tops = results ? KEYS.map((k) => argmax(results[k])) : [];
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${results ? "Xác suất của ba mô hình cho từng cảm xúc" : "Bảng so sánh, chưa có dữ liệu"}">`;
  KEYS.forEach((k, c) => { s += `<text class="colhead" x="${L + c * CW + CW / 2}" y="${T - 14}" text-anchor="middle">${MODELS[k].short}</text>`; });
  EMOTIONS.forEach((name, i) => {
    const y = T + i * RH;
    s += `<text class="lab" x="${L - 10}" y="${y + RH / 2 + 4.5}" text-anchor="end">${name}</text>`;
    KEYS.forEach((k, c) => {
      const x = L + c * CW + 2, p = results ? results[k][i] : null;
      s += `<rect x="${x}" y="${y + 2}" width="${CW - 4}" height="${RH - 4}" fill="${p === null ? "#eef1f4" : `rgba(29,63,156,${(0.05 + 0.95 * p).toFixed(3)})`}"/>`;
      s += `<text class="cell-val${p > 0.45 ? " on" : ""}" x="${x + (CW - 4) / 2}" y="${y + RH / 2 + 4.5}" text-anchor="middle">${p === null ? "—" : pct(p)}</text>`;
      if (results && tops[c] === i) s += `<rect class="pick" x="${x + 1}" y="${y + 3}" width="${CW - 6}" height="${RH - 6}"/>`;
    });
  });
  return s + "</svg>";
}

function summaryHtml(key, results) {
  if (!results) return `<dt>Dự đoán</dt><dd class="big idle">Chưa có ảnh</dd>`;
  if (key !== "all") {
    const p = results[key], order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
    return `<dt>Dự đoán</dt><dd class="big">${EMOTIONS[order[0]]}</dd>
      <dt>Xác suất</dt><dd>${pct(p[order[0]])}</dd>
      <dt>Hạng hai</dt><dd>${EMOTIONS[order[1]]}, ${pct(p[order[1]])}</dd>`;
  }
  const tops = KEYS.map((k) => argmax(results[k]));
  const count = (e) => tops.filter((t) => t === e).length;
  const mode = tops.reduce((a, b) => (count(b) > count(a) ? b : a));
  if (count(mode) === 1) return `<dt>Đồng thuận</dt><dd class="big">Không có</dd><dt>Chi tiết</dt><dd>Ba mô hình chọn ba lớp khác nhau.</dd>`;
  const odd = tops.findIndex((t) => t !== mode);
  return `<dt>Đồng thuận</dt><dd class="big">${EMOTIONS[mode]}</dd>
    <dt>Số mô hình</dt><dd>${count(mode)} trên 3${odd >= 0 ? `; ${MODELS[KEYS[odd]].short} chọn ${EMOTIONS[tops[odd]]}` : ""}</dd>`;
}

function captionHtml(key) {
  if (key === "all") return "<b>Hình 3.</b> Xác suất mỗi mô hình gán cho từng cảm xúc; màu càng đậm thì xác suất càng cao. Ô viền đậm là lớp được chọn.";
  return `<b>Hình 3.</b> Phân bố xác suất của ${MODELS[key].name} trên bảy lớp. Xác suất là ${MODELS[key].how}.`;
}

let last = [null, null];
function render(key, results) {
  last = [key, results];
  $("summary").innerHTML = summaryHtml(key, results);
  $("plot").innerHTML = key === "all" ? heatPlot(results) : barPlot(results && results[key]);
  $("plot-caption").innerHTML = captionHtml(key);
}

// Cell orientation histograms drawn as edge segments over the dimmed gray face
function drawHog(gray) {
  const c = $("crop-hog"), g = c.getContext("2d"), S = c.width, n = 8, step = S / n, bins = 9;
  g.clearRect(0, 0, S, S);
  g.drawImage(cropGray, 0, 0, S, S);
  g.fillStyle = "rgba(14,20,28,0.8)"; g.fillRect(0, 0, S, S);
  const cells = cellHist(gray, 64, 64), peak = Math.max(...cells) * 0.7;
  g.strokeStyle = "#f4f6f8"; g.lineWidth = 1.6; g.lineCap = "round";
  g.beginPath();
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let b = 0; b < bins; b++) {
    const v = Math.min(1, cells[(i * n + j) * bins + b] / peak);
    if (v < 0.05) continue;
    const half = (step * 0.46) * v, a = (((b + 0.5) * 180) / bins + 90) * (Math.PI / 180); // edge is perpendicular to the gradient
    const cx = (j + 0.5) * step, cy = (i + 0.5) * step;
    g.moveTo(cx - Math.cos(a) * half, cy - Math.sin(a) * half);
    g.lineTo(cx + Math.cos(a) * half, cy + Math.sin(a) * half);
  }
  g.stroke();
}

async function predict() {
  const key = selected();
  if (!hasFace) { render(key, null); return; }
  const keys = key === "all" ? KEYS : [key];
  const need = keys.filter((k) => !ready.has(k));
  if (need.length) say(`Đang tải ${need.map((k) => MODELS[k].name).join(", ")}…`);
  try {
    const results = {};
    for (const k of keys) results[k] = await run(k);
    if (selected() !== key) return; // user switched model meanwhile
    render(key, results);
    if (need.length) say(hasFace === "fallback" ? note.dataset.fallback : "", hasFace === "fallback");
  } catch (e) {
    console.error(e);
    say(`Không chạy được mô hình: ${e.message}. Kiểm tra kết nối mạng rồi thử lại.`, true);
  }
}

// ---------- image in ----------
function faceSquare(box, w, h) {
  // On RAF-DB faces BlazeFace's box already matches the aligned crop, so widen only slightly
  const side = Math.min(Math.max(box.width, box.height) * 1.05, w, h);
  let cx = box.originX + box.width / 2, cy = box.originY + box.height / 2;
  const x = Math.min(Math.max(cx - side / 2, 0), w - side), y = Math.min(Math.max(cy - side / 2, 0), h - side);
  return { x, y, side };
}

async function useImage(source, w, h) {
  const scale = Math.min(1, 1280 / Math.max(w, h));
  view.width = Math.round(w * scale); view.height = Math.round(h * scale);
  const ctx = view.getContext("2d");
  ctx.drawImage(source, 0, 0, view.width, view.height);
  $("empty").hidden = true;
  say("Đang tìm khuôn mặt…");

  let sq, fallback = false;
  try {
    const det = await detector();
    const largest = (faces) => faces.reduce((a, b) => (a.boundingBox.width * a.boundingBox.height >= b.boundingBox.width * b.boundingBox.height ? a : b)).boundingBox;
    let faces = det.detect(view).detections, box;
    if (faces.length) box = largest(faces);
    else {
      // Already-cropped faces fill the frame and BlazeFace misses them: retry with a margin around the image
      const m = Math.round(Math.max(view.width, view.height) * 0.4);
      const pad = document.createElement("canvas");
      pad.width = view.width + 2 * m; pad.height = view.height + 2 * m;
      const pg = pad.getContext("2d"); pg.fillStyle = "#808080"; pg.fillRect(0, 0, pad.width, pad.height); pg.drawImage(view, m, m);
      faces = det.detect(pad).detections;
      if (faces.length) { const b = largest(faces); box = { ...b, originX: b.originX - m, originY: b.originY - m }; }
    }
    if (box) sq = faceSquare(box, view.width, view.height);
  } catch (e) {
    console.error(e);
  }
  if (!sq) {
    fallback = true;
    const side = Math.min(view.width, view.height);
    sq = { x: (view.width - side) / 2, y: (view.height - side) / 2, side };
  }

  const crop = (c, s) => { const g = c.getContext("2d", { willReadFrequently: true }); g.imageSmoothingQuality = "high"; g.drawImage(view, sq.x, sq.y, sq.side, sq.side, 0, 0, s, s); };
  crop(cropRgb, 112); crop(cropGray, 64);
  const gctx = cropGray.getContext("2d");
  const gd = gctx.getImageData(0, 0, 64, 64), gray = toGray(gd.data, 64 * 64);
  for (let i = 0; i < gray.length; i++) gd.data.fill(Math.round(gray[i] * 255), 4 * i, 4 * i + 3);
  gctx.putImageData(gd, 0, 0);
  drawHog(gray);

  ctx.lineWidth = Math.max(3, view.width / 200);
  ctx.strokeStyle = fallback ? "#9a4a00" : "#e0a100";
  ctx.setLineDash(fallback ? [12, 8] : []);
  ctx.strokeRect(sq.x, sq.y, sq.side, sq.side);

  note.dataset.fallback = "Không tìm thấy khuôn mặt nên dùng phần giữa ảnh. Kết quả có thể sai; hãy thử ảnh chụp chính diện, mặt to và rõ.";
  hasFace = fallback ? "fallback" : true;
  say(fallback ? note.dataset.fallback : "", fallback);
  render(selected(), null);
  await predict();
}

const queue = (fn) => { busy = busy.then(fn, fn); return busy; };

async function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) { say("Tệp này không phải ảnh. Hãy chọn tệp JPG, PNG hoặc WebP.", true); return; }
  let bmp;
  try { bmp = await createImageBitmap(file); } catch { say("Không đọc được ảnh này. Hãy thử một ảnh khác.", true); return; }
  queue(() => useImage(bmp, bmp.width, bmp.height));
}

$("file").addEventListener("change", (e) => { loadFile(e.target.files[0]); e.target.value = ""; });

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("drag"); loadFile(e.dataTransfer.files[0]); });
document.addEventListener("paste", (e) => { const f = [...e.clipboardData.files].find((x) => x.type.startsWith("image/")); if (f) loadFile(f); });

document.querySelectorAll('input[name="model"]').forEach((r) => r.addEventListener("change", () => queue(predict)));
render(selected(), null);

let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => render(...last), 120); });

// Download while the user is still picking a photo: detector + default model first, the rest after
detector().catch(() => {});
session(selected()).then(() => session("cnn")).then(knnData).catch(() => {});
