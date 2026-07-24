import argparse

import torch

from surgoutpred.training import train_ensemble


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument(
        "--output",
        default="checkpoints/prognosis_ensemble.pth",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    train_ensemble(
        args.manifest,
        args.feature_dir,
        args.output,
        args.seeds,
        torch.device(args.device),
        args.epochs,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
