// Checks demo/hog.js against the Python HOG + KNN on real RAF-DB test images.
// Make the fixture first:  python demo/test/make_fixture.py   then:  node demo/test/check_hog.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { hog, knnVote } from "../hog.js";

const here = new URL(".", import.meta.url);
const fx = JSON.parse(readFileSync(new URL("fixture.json", here)));
const models = new URL("../models/", here);
const meta = JSON.parse(readFileSync(new URL("knn_hog.json", models)));
const bank = new Uint8Array(readFileSync(new URL("knn_hog_bank.u8", models)));
const labels = new Uint8Array(readFileSync(new URL("knn_hog_labels.u8", models)));

let worst = 0, same = 0;
for (const s of fx) {
  const h = hog(Float32Array.from(s.gray), 64, 64);
  for (let j = 0; j < h.length; j++) worst = Math.max(worst, Math.abs(h[j] - s.hog[j]));
  if (knnVote(h, bank, labels, meta.dim, meta.k).best === s.pred) same++;
}
console.log(`max |hog diff| = ${worst.toExponential(2)}, knn agree ${same}/${fx.length}`);
assert.ok(worst < 1e-3, "HOG differs from Python");
assert.ok(same >= fx.length - 1, "KNN predictions differ from Python");
