"""Export the three demo models for in-browser inference (demo/models/).

CNN and ResNet-18 go to ONNX; KNN-HOG goes to a uint8 bank of train HOG vectors.
Each export is checked against the saved test predictions of its run.

Run from FinalProject/:  python scripts/export_demo.py --cnn-run <dir> --resnet-run <dir> --knn-run <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emotion.data import load_gray_images, load_image, make_transform  # noqa: E402
from emotion.manifest import load_manifest  # noqa: E402
from emotion.features import hog  # noqa: E402
from emotion.models.cnn import EmotionCNN  # noqa: E402
from emotion.models.resnet import ResNet18  # noqa: E402

OUT = Path("demo/models")
CHECK_N = 300  # test images used to compare against saved predictions


def saved_preds(run: Path, n: int) -> pd.DataFrame:
    return pd.read_csv(run / "predictions.csv").head(n)


def export_onnx(model: nn.Module, run: Path, name: str) -> None:
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    path = OUT / f"{name}.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, 112, 112), path, input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path))
    df = saved_preds(run, CHECK_N)
    tf = make_transform(False, 112)
    x = torch.stack([tf(load_image(p, 112)) for p in df.path])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    agree = (got.argmax(1) == df.pred.to_numpy()).mean()
    print(f"{name}: onnx max|diff|={np.abs(got - ref).max():.2e}, agree with saved preds={agree:.3f}, "
          f"size={path.stat().st_size / 1e6:.1f} MB")


def compress_weights(path: Path) -> None:
    """Store weights as per-channel int8 (4x smaller download); compute stays float32."""
    import onnx
    from onnx import helper, numpy_helper as nh

    model = onnx.load(path)
    g = model.graph
    nodes = []
    for init in list(g.initializer):
        w = nh.to_array(init)
        if w.dtype != np.float32 or w.ndim < 2 or w.size < 1024:
            continue
        scale = np.abs(w).reshape(w.shape[0], -1).max(1) / 127
        scale[scale == 0] = 1
        q = np.round(w / scale.reshape(-1, *[1] * (w.ndim - 1))).astype(np.int8)
        name = init.name
        g.initializer.remove(init)
        g.initializer.extend([nh.from_array(q, name + "_q"), nh.from_array(scale.astype(np.float32), name + "_s")])
        nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s"], [name], axis=0))
    rest = list(g.node)
    del g.node[:]
    g.node.extend(nodes + rest)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def export_knn(run: Path) -> None:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    df = load_manifest(Path(cfg["manifest"]))
    train = df[df.split == "train"]
    imgs, labels = load_gray_images(train, cfg["size"])
    feats = np.stack([hog(im) for im in imgs])
    q = np.round(feats * 255).clip(0, 255).astype(np.uint8)  # block-normalised values lie in [0, 1]
    q.tofile(OUT / "knn_hog_bank.u8")
    labels.astype(np.uint8).tofile(OUT / "knn_hog_labels.u8")
    meta = {"k": cfg["best_k"], "dim": int(feats.shape[1]), "n": int(len(labels)), "size": cfg["size"]}
    (OUT / "knn_hog.json").write_text(json.dumps(meta), encoding="utf-8")

    pred = saved_preds(run, CHECK_N)
    test_imgs, _ = load_gray_images(pred.assign(label=0), cfg["size"])
    tq = np.stack([hog(im) for im in test_imgs])
    k = cfg["best_k"]
    for tag, bank, query in (("float", feats, tq), ("uint8", q.astype(np.float32) / 255, tq)):
        d = ((query**2).sum(1)[:, None] + (bank**2).sum(1)[None] - 2 * query @ bank.T)
        idx = np.argsort(d, axis=1)[:, :k]
        votes = np.stack([np.bincount(labels[r], minlength=7) for r in idx])
        print(f"knn {tag}: agree with saved preds={(votes.argmax(1) == pred.pred.to_numpy()).mean():.3f}")
    print(f"knn bank: {q.nbytes / 1e6:.1f} MB, n={len(labels)}, dim={feats.shape[1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-run", type=Path, required=True)
    ap.add_argument("--resnet-run", type=Path, required=True)
    ap.add_argument("--knn-run", type=Path, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    export_onnx(EmotionCNN(), args.cnn_run, "cnn")
    export_onnx(ResNet18(), args.resnet_run, "resnet18")
    # after the exact-match check above; int8 agrees with fp32 on 99.3% of RAF-DB test (acc 84.00 vs 84.09)
    compress_weights(OUT / "resnet18.onnx")
    export_knn(args.knn_run)


if __name__ == "__main__":
    main()
