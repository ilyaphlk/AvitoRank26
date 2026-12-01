"""Recreate the local data/dev layout from the raw splits with symlinks, so every config runs unchanged on a
cloud worker: dev train = first 100 train partitions, dev val = first 16 val, holdout = val 16-63, dev test =
first test partition (the same files as the local copies, by name).

    python workspace/cloud/dev_layout.py <data dir>
"""

import sys
from pathlib import Path

LAYOUT = [  # (dev directory, raw impressions directory, partitions)
    ("dev/raw/train/full", "raw/train/impressions", slice(0, 100)),
    ("dev/raw/val/full", "raw/val/impressions", slice(0, 16)),
    ("dev/raw/val/holdout", "raw/val/impressions", slice(16, 64)),
    ("dev/raw/test", "raw/test/impressions", slice(0, 1)),
]


def main(data: Path) -> None:
    for dev, raw, part in LAYOUT:
        files = sorted((data / raw).glob("*.parquet"))[part]
        target = data / dev
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            link = target / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
        print(f"{dev}: {len(files)} partitions")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
