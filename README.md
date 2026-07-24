# Code for paper: Postoperative Outcome Prediction and Moment-Level Event Localization from Surgical Videos via Hierarchical Activity Recognition

This repository contains the code implementation of our framework for postoperative outcome prediction and moment-level event localization from surgical videos.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Place the released model weights in `checkpoints/`:

```text
checkpoints/
├── activity_fold012.pth
├── activity_fold34.pth
└── prognosis_ensemble.pth
```

Model weights can be downloaded from [here](https://drive.google.com/drive/folders/1Y1KOMgtcB96VkeP4GprTHqe1SsDtlULP?usp=drive_link).

Run inference on a preprocessed surgical video:

```bash
python infer.py \
    --video example.mp4 \
    --checkpoint-dir checkpoints \
    --output result.json \
    --device cuda
```

## Training

Prepare a video manifest with the columns `case_id` and `video`, then extract
the activity features:

```bash
python extract_features.py \
    --manifest videos.csv \
    --checkpoint-dir checkpoints \
    --output-dir features \
    --device cuda
```

Prepare a split manifest with the columns `case_id`, `label`, `fold`, and
`split`. Folds are numbered from 0 to 4, and `split` is either `train` or
`val`; label 1 denotes non-recovery. Train the five-fold, five-seed prognosis
ensemble with:

```bash
python train.py \
    --manifest splits.csv \
    --feature-dir features \
    --output checkpoints/prognosis_ensemble.pth \
    --device cuda
```

## Output

The prediction is saved as a JSON file. A shortened example is shown below:

```json
{
  "probability_of_non_recovery": 0.73,
  "member_probabilities": [0.71, 0.75, 0.72],
  "timeline": [
    {
      "time_sec": 0,
      "phase_id": 0,
      "step_id": 0,
      "risk_score": 0.64,
      "safety_score": 0.28
    }
  ]
}
```

- `probability_of_non_recovery`: final ensemble prediction between 0 and 1.
- `member_probabilities`: predictions from the 25 individual ensemble members.
- `timeline`: moment-level predictions, including the video timestamp, predicted phase and step class IDs, and risk and safety scores.
