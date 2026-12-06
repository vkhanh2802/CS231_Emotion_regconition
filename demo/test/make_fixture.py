"""Write demo/test/fixture.json: gray pixels, Python HOG and KNN prediction for 20 RAF-DB test images."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from emotion.data import load_gray_images  # noqa: E402
from emotion.features import hog_batch  # noqa: E402
from emotion.knn import KNNClassifier  # noqa: E402
from emotion.manifest import load_manifest  # noqa: E402

models = ROOT / "demo/models"
meta = json.loads((models / "knn_hog.json").read_text())
bank = np.fromfile(models / "knn_hog_bank.u8", np.uint8).reshape(-1, meta["dim"]).astype(np.float32) / 255
labels = np.fromfile(models / "knn_hog_labels.u8", np.uint8).astype(np.int64)

df = load_manifest(ROOT / "data/manifests/rafdb.csv")
test = df[df.split == "test"].sample(20, random_state=0)
gray, _ = load_gray_images(test, meta["size"])
feats = hog_batch(gray)
pred = KNNClassifier(k=meta["k"]).fit(bank, labels).predict(feats)
out = [{"gray": g.ravel().tolist(), "hog": f.tolist(), "pred": int(p)} for g, f, p in zip(gray, feats, pred)]
(Path(__file__).parent / "fixture.json").write_text(json.dumps(out))
print("wrote", len(out))
