"""CLI to generate/load marketplace data, train the ResaleEngine, and save artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from resale_engine.config import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_METRICS_PATH,
)
from resale_engine.data.simulator import (
    augment_mercari_dataframe,
    generate_marketplace_dataset,
)
from resale_engine.models.pipeline import ResaleEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Second-Hand Resale Liquidity & Price-Decay Engine."
    )
    parser.add_argument(
        "--n-listings",
        type=int,
        default=8000,
        help="Number of synthetic marketplace listings to generate (ignored if --mercari-path is set).",
    )
    parser.add_argument(
        "--mercari-path",
        type=Path,
        default=None,
        help="Optional path to Kaggle Mercari train.tsv/csv to augment with survival events.",
    )
    parser.add_argument(
        "--mercari-sample",
        type=int,
        default=12000,
        help="Max rows to sample when loading --mercari-path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--bundle-path",
        type=Path,
        default=DEFAULT_BUNDLE_PATH,
        help="Output path for trained joblib model bundle.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mercari_path is not None:
        print(f"Loading Mercari dataset from {args.mercari_path}...")
        sep = "\t" if args.mercari_path.suffix.lower() == ".tsv" else ","
        raw_df = pd.read_csv(args.mercari_path, sep=sep)
        if len(raw_df) > args.mercari_sample:
            raw_df = raw_df.sample(n=args.mercari_sample, random_state=args.seed).reset_index(drop=True)
        listings_df, events_df = augment_mercari_dataframe(raw_df, seed=args.seed)
        DEFAULT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        listings_df.to_csv(DEFAULT_DATASET_PATH, index=False)
    else:
        print(f"Generating {args.n_listings:,} multi-category resale listings with survival events...")
        listings_df, events_df = generate_marketplace_dataset(
            n_listings=args.n_listings,
            seed=args.seed,
            save_path=DEFAULT_DATASET_PATH,
        )

    print(
        f"Dataset ready: {len(listings_df):,} listings | "
        f"{len(events_df):,} daily person-period observations | "
        f"sell-through={listings_df['sold'].mean() * 100:.1f}%"
    )

    engine = ResaleEngine(random_state=args.seed)
    print("Training Fair Market Value, Price-Decay, and Right-Censored Survival models...")
    metrics = engine.fit_and_evaluate(listings_df, events_df)

    engine.save(bundle_path=args.bundle_path, metrics_path=DEFAULT_METRICS_PATH)
    print(f"\nSaved trained engine bundle to: {args.bundle_path}")
    print("\nHeld-Out Evaluation Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
