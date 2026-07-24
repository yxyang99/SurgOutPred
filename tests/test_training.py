import csv

import numpy as np
import torch

import surgoutpred.training as training_module
from surgoutpred.prognosis_model import DualBranchMIL
from surgoutpred.training import (
    PrognosisDataset,
    collate_samples,
    compute_normalizer,
    compute_training_loss,
    train_ensemble,
    train_model,
)


def make_features(seed, time=3):
    rng = np.random.default_rng(seed)
    instances = rng.normal(size=(time, 5, 46)).astype(np.float32)
    instances[..., :7] = rng.uniform(
        0.01,
        0.08,
        size=(time, 5, 7),
    )
    instances[..., 7:21] = rng.uniform(
        0.1,
        0.9,
        size=(time, 5, 14),
    )
    instance_mask = np.zeros((time, 5), dtype=bool)
    instance_mask[:, -1] = True
    return {
        "visual": rng.normal(size=(time, 768)).astype(np.float32),
        "phase": rng.normal(size=(time, 11)).astype(np.float32),
        "step": rng.normal(size=(time, 21)).astype(np.float32),
        "phase_confidence": rng.random(time).astype(np.float32),
        "step_confidence": rng.random(time).astype(np.float32),
        "instrument_confidence": rng.random(time).astype(np.float32),
        "instance_scores": rng.random((time, 5)).astype(np.float32),
        "instances": instances,
        "instance_mask": instance_mask,
    }


def make_samples():
    return [
        {
            "case_id": f"case{index}",
            "label": float(index % 2),
            "features": make_features(index, time=3 + index % 2),
        }
        for index in range(4)
    ]


def test_normalizer_and_collate():
    samples = make_samples()
    normalizer = compute_normalizer(
        [sample["features"] for sample in samples]
    )
    dataset = PrognosisDataset(samples, normalizer)
    batch = collate_samples([dataset[0], dataset[1]])

    assert normalizer["mean"]["mae_feature"].shape == (768,)
    assert normalizer["mean"]["processed_instance_feature"].shape == (25,)
    assert batch["visual"].shape == (2, 4, 768)
    assert batch["padding_mask"][0, -1]
    assert not batch["padding_mask"][1, -1]


def test_training_loss_backward():
    samples = make_samples()
    normalizer = compute_normalizer(
        [sample["features"] for sample in samples]
    )
    dataset = PrognosisDataset(samples, normalizer)
    batch = collate_samples([dataset[0], dataset[1]])
    features = {
        key: batch[key]
        for key in (
            "visual",
            "phase",
            "step",
            "instances",
            "instance_scores",
            "instance_mask",
            "phase_confidence",
            "step_confidence",
            "instrument_confidence",
            "padding_mask",
        )
    }
    model = DualBranchMIL().train()
    loss, prediction, losses = compute_training_loss(
        model,
        features,
        batch["label"],
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert prediction.shape == (2,)
    assert set(losses) == set(training_module.LOSS_WEIGHTS)
    assert model.pos_mlp_mil.pred_head[-1].weight.grad is not None


def test_train_model_one_epoch():
    samples = make_samples()
    normalizer = compute_normalizer(
        [sample["features"] for sample in samples]
    )
    dataset = PrognosisDataset(samples, normalizer)
    state = train_model(
        dataset,
        dataset,
        seed=0,
        device=torch.device("cpu"),
        epochs=1,
        batch_size=4,
    )
    DualBranchMIL().load_state_dict(state, strict=True)


def test_train_ensemble_checkpoint(tmp_path, monkeypatch):
    feature_directory = tmp_path / "features"
    for activity in ("fold012", "fold34"):
        directory = feature_directory / activity
        directory.mkdir(parents=True)
        for index in range(4):
            np.savez(
                directory / f"case{index}.npz",
                **make_features(index),
            )

    manifest = tmp_path / "splits.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("case_id", "label", "fold", "split"),
        )
        writer.writeheader()
        for fold in range(5):
            for index in range(4):
                writer.writerow(
                    {
                        "case_id": f"case{index}",
                        "label": index % 2,
                        "fold": fold,
                        "split": "train" if index < 2 else "val",
                    }
                )

    monkeypatch.setattr(
        training_module,
        "train_model",
        lambda *args, **kwargs: DualBranchMIL().state_dict(),
    )
    output = tmp_path / "prognosis_ensemble.pth"
    checkpoint = train_ensemble(
        manifest,
        feature_directory,
        output,
        seeds=[0],
        device=torch.device("cpu"),
        epochs=1,
        batch_size=2,
    )
    saved = torch.load(output, map_location="cpu", weights_only=False)

    assert len(checkpoint["folds"]) == 5
    assert len(saved["folds"][0]["models"]) == 1
    assert saved["folds"][3]["activity"] == "fold34"
