"""Build manifests and EDA figures. Run from FinalProject/:

python -m scripts.build_manifests --rafdb datasets/RAF_DB \
    --expw-labels datasets/label.lst --expw-images datasets/ExpwCleaned/train
"""

import argparse
from pathlib import Path

from emotion import manifest
from emotion.eda import plot_class_distribution, plot_sample_grid
from emotion.labels import EMOTIONS
from emotion.manifest import build_expw_manifest, build_rafdb_manifest, save_manifest


def main(argv: list[str] | None = None) -> None:
    """Build each dataset given on the command line."""
    parser = argparse.ArgumentParser(description="Dựng manifest và hình EDA.")
    parser.add_argument("--rafdb", type=Path)
    parser.add_argument("--expw-labels", type=Path)
    parser.add_argument("--expw-images", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/manifests"))
    parser.add_argument("--eda", type=Path, default=Path("results/eda"))
    args = parser.parse_args(argv)
    if (args.expw_labels is None) != (args.expw_images is None):
        parser.error("--expw-labels và --expw-images phải đi cùng nhau")
    if args.rafdb is None and args.expw_labels is None:
        parser.error("cần --rafdb hoặc cặp --expw-labels/--expw-images")

    builders = {}
    if args.rafdb:
        builders["rafdb"] = lambda: build_rafdb_manifest(args.rafdb)
    if args.expw_labels:
        builders["expw"] = lambda: build_expw_manifest(args.expw_labels, args.expw_images)

    for name, build in builders.items():
        df = build()
        save_manifest(df, args.out / f"{name}.csv")
        if not all(Path(p).is_relative_to(manifest.PROJECT_ROOT) for p in df.path):
            print(f"CẢNH BÁO: ảnh của {name} nằm ngoài {manifest.PROJECT_ROOT}; "
                  "manifest giữ đường dẫn tuyệt đối, máy khác không dùng được.")
        plot_class_distribution(df, args.eda / f"{name}_distribution.png")
        plot_sample_grid(df, args.eda / f"{name}_samples.png")
        table = df.groupby(["label", "split"]).size().unstack(fill_value=0)
        table.index = [EMOTIONS[i] for i in table.index]
        print(f"{name}: {len(df)} ảnh\n{table}\n")


if __name__ == "__main__":
    main()
