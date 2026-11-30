"""Run the classical KNN baselines with the same manifest and result format as run_nn."""

import argparse
import csv
from pathlib import Path

import numpy as np

from emotion.data import load_gray_images
from emotion.features import hog_batch
from emotion.knn import KNNClassifier
from emotion.labels import NUM_CLASSES
from emotion.manifest import load_manifest
from emotion.metrics import classification_report, confusion_matrix
from emotion.pca import PCA
from emotion.results_io import write_run


def _extract_features(df, features_mode: str) -> tuple[np.ndarray, np.ndarray]:
    if features_mode == "pixel_pca":
        imgs, y = load_gray_images(df, size=48)
        X = imgs.reshape(imgs.shape[0], -1).astype(np.float32)
        return X, y
    elif features_mode == "hog":
        imgs, y = load_gray_images(df, size=64)
        X = hog_batch(imgs)
        return X, y
    else:
        raise ValueError(f"Unknown features mode: {features_mode}")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Run KNN emotion classification.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to train/val manifest CSV.")
    parser.add_argument(
        "--features",
        required=True,
        choices=["pixel_pca", "hog"],
        help="Feature representation.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--test-manifest",
        type=Path,
        help="Optional separate manifest CSV for test split.",
    )
    parser.add_argument("--pca-dims", type=int, default=100, help="PCA target dimensions.")
    parser.add_argument(
        "--ks",
        default="1,3,5,7,9,15,21",
        help="Comma-separated candidate k values.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    args = parser.parse_args(argv)

    ks = sorted({int(x.strip()) for x in args.ks.split(",") if x.strip()})
    df_main = load_manifest(args.manifest)
    df_train = df_main[df_main["split"] == "train"].reset_index(drop=True)
    df_val = df_main[df_main["split"] == "val"].reset_index(drop=True)

    if args.test_manifest is not None:
        df_test_src = load_manifest(args.test_manifest)
    else:
        df_test_src = df_main
    df_test = df_test_src[df_test_src["split"] == "test"].reset_index(drop=True)
    for split, frame in (("train", df_train), ("val", df_val), ("test", df_test)):
        if frame.empty:
            source = args.test_manifest if split == "test" and args.test_manifest else args.manifest
            raise ValueError(f"no {split} images in {source}")

    X_train, y_train = _extract_features(df_train, args.features)
    X_val, y_val = _extract_features(df_val, args.features)
    X_test, y_test = _extract_features(df_test, args.features)

    pca_used_dims = None
    if args.features == "pixel_pca":
        n_comp = min(args.pca_dims, X_train.shape[0], X_train.shape[1])
        pca = PCA(n_components=n_comp)
        pca.fit(X_train)
        X_train = pca.transform(X_train)
        X_val = pca.transform(X_val)
        X_test = pca.transform(X_test)
        pca_used_dims = n_comp

    # Grid search (k, metric) on validation set
    valid_ks = [k for k in ks if 1 <= k <= len(X_train)]
    if not valid_ks:
        raise ValueError("--ks must include a value between 1 and the training set size.")
    max_k = max(valid_ks)
    curve_rows = []
    best_score = -1.0
    best_k = valid_ks[0]
    best_metric = "euclidean"

    for metric in ("euclidean", "cosine"):
        clf = KNNClassifier(k=max_k, metric=metric, num_classes=NUM_CLASSES)
        clf.fit(X_train, y_train)
        distances, indices = clf.kneighbors(X_val, k=max_k)
        for k in valid_ks:
            val_pred = clf.predict_from_neighbors(distances[:, :k], indices[:, :k])
            cm_val = confusion_matrix(y_val, val_pred, num_classes=NUM_CLASSES)
            val_f1 = classification_report(cm_val)["macro_f1"]
            curve_rows.append((k, metric, val_f1))

            # Tie-break: higher val_macro_f1, then smaller k
            if (val_f1, -k) > (best_score, -best_k):
                best_score = val_f1
                best_k = k
                best_metric = metric

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "k_curve.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "metric", "val_macro_f1"])
        for k, metric, score in curve_rows:
            writer.writerow([k, metric, f"{score:.6f}"])

    # Evaluate once on test set using best hyperparameters
    best_clf = KNNClassifier(k=best_k, metric=best_metric, num_classes=NUM_CLASSES)
    best_clf.fit(X_train, y_train)
    distances, indices = best_clf.kneighbors(X_test)
    y_pred = best_clf.predict_from_neighbors(distances, indices)
    probs = best_clf.proba_from_neighbors(indices)

    config = {
        "model": "knn",
        "features": args.features,
        "size": 48 if args.features == "pixel_pca" else 64,
        "pca_dims": pca_used_dims,
        "best_k": best_k,
        "best_metric": best_metric,
        "val_macro_f1": float(best_score),
        "manifest": args.manifest.as_posix(),
        "test_manifest": (args.test_manifest or args.manifest).as_posix(),
        "num_classes": NUM_CLASSES,
        "seed": args.seed,
    }

    metrics = write_run(
        out_dir=args.out_dir,
        config=config,
        y_true=y_test,
        y_pred=y_pred,
        probs=probs,
        paths=df_test["path"].tolist(),
        history=None,
    )
    print(f"test: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} -> {args.out_dir}")
    return metrics


if __name__ == "__main__":
    main()
