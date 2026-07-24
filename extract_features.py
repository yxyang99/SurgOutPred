import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from surgoutpred.activity_model import extract_activity_features_with_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_directory = Path(args.checkpoint_dir)
    output_directory = Path(args.output_dir)
    with open(args.manifest, newline="", encoding="utf-8") as file:
        videos = list(csv.DictReader(file))

    for activity in ("fold012", "fold34"):
        model = torch.jit.load(
            str(checkpoint_directory / f"activity_{activity}.pth"),
            map_location=args.device,
        )
        model.eval()
        activity_directory = output_directory / activity
        activity_directory.mkdir(parents=True, exist_ok=True)

        for row in videos:
            print(f"{activity}: {row['case_id']}")
            features = extract_activity_features_with_model(
                row["video"],
                model,
                args.device,
                args.batch_size,
            )
            np.savez(
                activity_directory / f"{row['case_id']}.npz",
                **features,
            )


if __name__ == "__main__":
    main()
