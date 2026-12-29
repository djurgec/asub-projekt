"""Create splits/folds.csv: 5 folds, with all tiles of a slide in the same fold.

splits/slides.csv (slide of every tile) comes from the PCam dataset: https://zenodo.org/records/2546921
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = Path(__file__).resolve().parents[1] / "splits"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=SPLITS.parent / "data" / "train_labels.csv")
    ap.add_argument("--slides", type=Path, default=SPLITS / "slides.csv", help="slide of every tile")
    ap.add_argument("--out", type=Path, default=SPLITS / "folds.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.slides).merge(pd.read_csv(args.labels), on="id", validate="1:1")
    df = df.sort_values("id", ignore_index=True)     # same order as the memmaps

    df["fold"] = -1
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for k, (_, val) in enumerate(cv.split(df, df["label"], groups=df["slide"])):
        df.loc[val, "fold"] = k
    assert (df["fold"] >= 0).all(), "some rows were not assigned a fold"
    assert (df.groupby("slide")["fold"].nunique() == 1).all(), "a slide ended up in two folds"

    df[["id", "label", "fold"]].to_csv(args.out, index=False, lineterminator="\n")
    print(df.groupby("fold").agg(tiles=("label", "size"), tumour_rate=("label", "mean"),
                                 slides=("slide", "nunique")).round(3).to_string())
    print(f"\nwrote {args.out}  ({len(df)} tiles, {df['slide'].nunique()} slides, seed {args.seed})")


if __name__ == "__main__":
    main()
