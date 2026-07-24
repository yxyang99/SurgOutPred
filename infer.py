import argparse
import json
from pathlib import Path

import numpy as np
import torch

from surgoutpred import extract_activity_features, run_prognosis_folds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--output", default="result.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)
    prognosis_checkpoint = torch.load(
        checkpoint_dir / "prognosis_ensemble.pth",
        map_location="cpu",
        weights_only=False,
    )

    features_012 = extract_activity_features(
        args.video,
        checkpoint_dir / "activity_fold012.pth",
        args.device,
        args.batch_size,
    )
    probabilities_012, risks_012, safety_012 = run_prognosis_folds(
        features_012,
        prognosis_checkpoint,
        [0, 1, 2],
        args.device,
    )

    features_34 = extract_activity_features(
        args.video,
        checkpoint_dir / "activity_fold34.pth",
        args.device,
        args.batch_size,
    )
    probabilities_34, risks_34, safety_34 = run_prognosis_folds(
        features_34,
        prognosis_checkpoint,
        [3, 4],
        args.device,
    )

    probabilities = probabilities_012 + probabilities_34
    risk_timeline = np.stack(risks_012 + risks_34).mean(axis=0)
    safety_timeline = np.stack(safety_012 + safety_34).mean(axis=0)
    times = features_012["times"]
    phase_probability = (
        torch.softmax(torch.from_numpy(features_012["phase"]), dim=-1)
        + torch.softmax(torch.from_numpy(features_34["phase"]), dim=-1)
    ) / 2
    step_probability = (
        torch.softmax(torch.from_numpy(features_012["step"]), dim=-1)
        + torch.softmax(torch.from_numpy(features_34["step"]), dim=-1)
    ) / 2
    phase_ids = phase_probability.argmax(dim=-1).numpy()
    step_ids = step_probability.argmax(dim=-1).numpy()

    result = {
        "probability_of_non_recovery": float(np.mean(probabilities)),
        "member_probabilities": probabilities,
        "timeline": [
            {
                "time_sec": int(time),
                "phase_id": int(phase),
                "step_id": int(step),
                "risk_score": float(risk),
                "safety_score": float(safety),
            }
            for time, phase, step, risk, safety in zip(
                times,
                phase_ids,
                step_ids,
                risk_timeline,
                safety_timeline,
            )
        ],
    }
    Path(args.output).write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
