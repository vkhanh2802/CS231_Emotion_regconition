// HOG + KNN in the browser, mirroring emotion/features.py and emotion/knn.py.

export const CELL = 8, BLOCK = 2, BINS = 9;

/** Per-cell orientation histograms of a gray image: Float64Array((h/CELL)*(w/CELL)*BINS). */
export function cellHist(img, h, w) {
  const at = (y, x) => img[Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))];
  const cy = h / CELL, cx = w / CELL;
  const cells = new Float64Array(cy * cx * BINS);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const gx = at(y, x + 1) - at(y, x - 1);
      const gy = at(y + 1, x) - at(y - 1, x);
      const mag = Math.hypot(gx, gy);
      let ang = (Math.atan2(gy, gx) * 180) / Math.PI;
      ang = ((ang % 180) + 180) % 180;
      const b = Math.min(BINS - 1, Math.max(0, Math.floor(ang / (180 / BINS))));
      cells[((Math.floor(y / CELL) * cx) + Math.floor(x / CELL)) * BINS + b] += mag;
    }
  }
  return cells;
}

/** HOG of a gray image (Float32Array, h*w, values in [0,1]); same layout as features.hog. */
export function hog(img, h, w) {
  const cells = cellHist(img, h, w);
  const cy = h / CELL, cx = w / CELL;
  const nby = cy - BLOCK + 1, nbx = cx - BLOCK + 1, bl = BLOCK * BLOCK * BINS;
  const out = new Float32Array(nby * nbx * bl);
  const v = new Float64Array(bl);
  for (let by = 0; by < nby; by++) {
    for (let bx = 0; bx < nbx; bx++) {
      let i = 0, sq = 0;
      for (let dy = 0; dy < BLOCK; dy++)
        for (let dx = 0; dx < BLOCK; dx++)
          for (let b = 0; b < BINS; b++) {
            const val = cells[((by + dy) * cx + bx + dx) * BINS + b];
            v[i++] = val; sq += val * val;
          }
      const norm = Math.sqrt(sq + 1e-12);
      const o = (by * nbx + bx) * bl;
      for (let j = 0; j < bl; j++) out[o + j] = v[j] / norm;
    }
  }
  return out;
}

/**
 * Euclidean KNN vote over a uint8 bank (values = round(255 * hog)).
 * Returns per-class vote share; ties broken like knn.py (smaller distance sum, then smaller index).
 */
export function knnVote(q, bank, labels, dim, k, numClasses = 7) {
  const n = labels.length;
  const qs = new Float32Array(dim);
  for (let j = 0; j < dim; j++) qs[j] = q[j] * 255;
  const dist = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let d = 0, o = i * dim;
    for (let j = 0; j < dim; j++) { const t = qs[j] - bank[o + j]; d += t * t; }
    dist[i] = d;
  }
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => dist[a] - dist[b]).slice(0, k);
  const votes = new Array(numClasses).fill(0), dsum = new Array(numClasses).fill(0);
  for (const i of idx) { votes[labels[i]]++; dsum[labels[i]] += Math.sqrt(dist[i]) / 255; }
  let best = 0;
  for (let c = 1; c < numClasses; c++)
    if (votes[c] > votes[best] || (votes[c] === votes[best] && dsum[c] < dsum[best])) best = c;
  return { probs: votes.map((v) => v / k), best };
}

/** PIL "L" conversion: L = (299R + 587G + 114B) / 1000, as float in [0,1]. */
export function toGray(rgba, n) {
  const g = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[4 * i], gg = rgba[4 * i + 1], b = rgba[4 * i + 2];
    g[i] = Math.floor((r * 19595 + gg * 38470 + b * 7471 + 0x8000) / 65536) / 255;
  }
  return g;
}
