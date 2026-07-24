import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader, Dataset

from .features import action_to_logit, instrument_to_logit, normalize_features
from .prognosis_model import (
    INSTANCE_PROJECTION_DIM,
    LSE_TAU,
    NUM_EXPERTS,
    PROJECTION_DIM,
    STEM_DIM,
    DualBranchMIL,
)


FEATURE_KEYS = (
    "visual",
    "phase",
    "step",
    "phase_confidence",
    "step_confidence",
    "instrument_confidence",
    "instance_scores",
    "instances",
    "instance_mask",
)

LOSS_WEIGHTS = {
    "bag_bce": 1.0,
    "ranking": 2.7,
    "bag_bce_weighted": 0.0,
    "bpr_hard": 0.2,
    "attention_bag_bce": 1.0,
    "attention_ranking": 2.7,
    "attention_bag_bce_weighted": 0.0,
    "attention_bpr_hard": 0.2,
    "sparsity": 0.03,
    "smooth": 0.03,
    "orthogonality": 3e-4,
    "balance": 12.0,
    "activation_sparsity": 0.2,
}


def checkpoint_config():
    return {
        "projection_dim": PROJECTION_DIM,
        "instance_projection_dim": INSTANCE_PROJECTION_DIM,
        "gru_hidden_dim": PROJECTION_DIM,
        "num_experts": NUM_EXPERTS,
        "stem_dim": STEM_DIM,
        "lse_tau": LSE_TAU,
        "max_instances": 5,
    }


def load_feature_file(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in FEATURE_KEYS}


def compute_normalizer(features):
    accumulators = {}

    def accumulate(name, values):
        values = values.astype(np.float64)
        if name not in accumulators:
            dimension = values.shape[-1]
            accumulators[name] = [
                np.zeros(dimension, dtype=np.float64),
                np.zeros(dimension, dtype=np.float64),
                0,
            ]
        accumulator = accumulators[name]
        accumulator[0] += values.sum(axis=0)
        accumulator[1] += (values ** 2).sum(axis=0)
        accumulator[2] += len(values)

    for item in features:
        accumulate("mae_feature", item["visual"])
        accumulate("phase_pred", item["phase"])
        accumulate("step_pred", item["step"])

        valid = ~item["instance_mask"]
        instances = item["instances"]
        accumulate(
            "processed_instance_instrument",
            instrument_to_logit(instances[..., :7])[valid],
        )
        accumulate(
            "processed_instance_action",
            action_to_logit(instances[..., 7:21])[valid],
        )
        accumulate(
            "processed_instance_feature",
            instances[..., 21:][valid],
        )

    means = {}
    stds = {}
    for name, (total, squared_total, count) in accumulators.items():
        mean = total / count
        variance = squared_total / count - mean ** 2
        means[name] = mean.astype(np.float32)
        stds[name] = np.sqrt(np.maximum(variance, 0)).astype(np.float32)
    return {"mean": means, "std": stds}


class PrognosisDataset(Dataset):
    def __init__(self, samples, normalizer):
        self.samples = [
            {
                "case_id": sample["case_id"],
                "label": sample["label"],
                "features": normalize_features(
                    sample["features"],
                    normalizer,
                ),
            }
            for sample in samples
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_samples(samples):
    batch_size = len(samples)
    max_time = max(len(sample["features"]["visual"]) for sample in samples)
    batch = {
        "visual": torch.zeros(batch_size, max_time, 768),
        "phase": torch.zeros(batch_size, max_time, 11),
        "step": torch.zeros(batch_size, max_time, 21),
        "instances": torch.zeros(batch_size, max_time, 5, 46),
        "instance_scores": torch.zeros(batch_size, max_time, 5),
        "instance_mask": torch.ones(
            batch_size,
            max_time,
            5,
            dtype=torch.bool,
        ),
        "phase_confidence": torch.zeros(batch_size, max_time),
        "step_confidence": torch.zeros(batch_size, max_time),
        "instrument_confidence": torch.zeros(batch_size, max_time),
        "padding_mask": torch.ones(
            batch_size,
            max_time,
            dtype=torch.bool,
        ),
        "label": torch.tensor(
            [sample["label"] for sample in samples],
            dtype=torch.float32,
        ),
        "case_id": [sample["case_id"] for sample in samples],
    }

    for index, sample in enumerate(samples):
        features = sample["features"]
        time = len(features["visual"])
        for name in (
            "visual",
            "phase",
            "step",
            "instances",
            "instance_scores",
            "phase_confidence",
            "step_confidence",
            "instrument_confidence",
        ):
            batch[name][index, :time] = torch.from_numpy(features[name])
        batch["instance_mask"][index, :time] = torch.from_numpy(
            features["instance_mask"]
        )
        batch["padding_mask"][index, :time] = False

    return batch


def add_feature_noise(batch):
    time_valid = (~batch["padding_mask"]).unsqueeze(-1)
    for name in ("visual", "phase", "step"):
        batch[name] += torch.randn_like(batch[name]) * 0.3 * time_valid

    instance_valid = ~batch["instance_mask"]
    scores = batch["instance_scores"]
    scores += torch.randn_like(scores) * 0.3 * instance_valid
    batch["instance_scores"] = scores.clamp(0, 1)

    instance_valid = instance_valid.unsqueeze(-1)
    instances = batch["instances"]
    instances[..., :7] += (
        torch.randn_like(instances[..., :7]) * 0.3 * instance_valid
    )
    instances[..., 7:21] += (
        torch.randn_like(instances[..., 7:21]) * 0.3 * instance_valid
    )
    instances[..., 21:] += (
        torch.randn_like(instances[..., 21:]) * 0.3 * instance_valid
    )
    return batch


def _label_smoothed_bce(logits, labels):
    targets = labels * (1.0 - 0.27) + 0.5 * 0.27
    return F.binary_cross_entropy_with_logits(logits, targets)


def _ranking_loss(logits, labels):
    positive_logits = logits[labels == 1]
    negative_logits = logits[labels == 0]
    if len(positive_logits) == 0 or len(negative_logits) == 0:
        return logits.sum() * 0
    positive = torch.sigmoid(positive_logits).unsqueeze(1)
    negative = torch.sigmoid(negative_logits).unsqueeze(0)
    return F.relu(1.0 - positive + negative).mean()


def _hard_negative_losses(logits, labels):
    probabilities = torch.sigmoid(logits)
    negative_indices = torch.nonzero(labels == 0).squeeze(1)
    positive_indices = torch.nonzero(labels == 1).squeeze(1)
    if len(negative_indices) == 0 or len(positive_indices) == 0:
        zero = logits.sum() * 0
        return zero, _label_smoothed_bce(logits, labels)
    negative_scores = probabilities[negative_indices]
    order = torch.argsort(negative_scores, descending=True)
    count = max(1, int(len(negative_indices) * 0.3))
    hard_negative_indices = negative_indices[order[:count]]
    positive_order = torch.randperm(
        len(positive_indices),
        device=logits.device,
    )
    pair_count = min(count, len(positive_indices))
    paired_positive_indices = positive_indices[positive_order[:pair_count]]
    bpr = -torch.log(
        torch.sigmoid(
            logits[paired_positive_indices]
            - logits[hard_negative_indices[:pair_count]]
        )
        + 1e-12
    ).mean()

    weights = torch.ones_like(logits)
    weights[hard_negative_indices] = 3.0
    targets = labels * (1.0 - 0.27) + 0.5 * 0.27
    weighted_bce = (
        F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )
        * weights
    ).sum() / weights.sum()
    return bpr, weighted_bce


def _sparsity_loss(timeline, mask):
    valid = (~mask).to(timeline.dtype)
    return (torch.sigmoid(timeline) * valid).sum() / valid.sum()


def _smooth_loss(timeline, mask):
    differences = (
        torch.sigmoid(timeline[:, :-1])
        - torch.sigmoid(timeline[:, 1:])
    ) ** 2
    valid = ~(mask[:, :-1] | mask[:, 1:])
    return (differences * valid).sum() / valid.sum()


def _orthogonality_loss(expert_values, mask):
    products = torch.bmm(
        expert_values.permute(1, 0, 2),
        expert_values.permute(1, 2, 0),
    )
    identity = torch.eye(
        NUM_EXPERTS,
        device=expert_values.device,
    ).unsqueeze(0)
    per_position = ((products - identity) ** 2).mean(dim=(1, 2))
    valid = (~mask.reshape(-1)).to(per_position.dtype)
    return (per_position * valid).sum() / valid.sum()


def _balance_loss(weights, mask):
    valid = (~mask).to(weights.dtype)
    average = (
        weights * valid.unsqueeze(-1)
    ).sum(dim=1) / valid.sum(dim=1, keepdim=True)
    return (torch.sum(average ** 2, dim=1) * NUM_EXPERTS - 1).mean()


def _activation_sparsity_loss(weights, mask):
    entropy = -(weights * torch.log(weights + 1e-9)).sum(dim=-1)
    valid = (~mask).to(weights.dtype)
    return (entropy * valid).sum() / valid.sum()


def _branch_losses(output, labels):
    bpr, weighted_bce = _hard_negative_losses(
        output["video_logit"],
        labels,
    )
    attention_bpr, attention_weighted_bce = _hard_negative_losses(
        output["attention_logit"],
        labels,
    )
    return {
        "bag_bce": _label_smoothed_bce(output["video_logit"], labels),
        "ranking": _ranking_loss(output["video_logit"], labels),
        "bag_bce_weighted": weighted_bce,
        "bpr_hard": bpr,
        "attention_bag_bce": _label_smoothed_bce(
            output["attention_logit"],
            labels,
        ),
        "attention_ranking": _ranking_loss(
            output["attention_logit"],
            labels,
        ),
        "attention_bag_bce_weighted": attention_weighted_bce,
        "attention_bpr_hard": attention_bpr,
        "sparsity": _sparsity_loss(
            output["timeline"],
            output["mask"],
        ),
        "smooth": _smooth_loss(
            output["timeline"],
            output["mask"],
        ),
        "orthogonality": _orthogonality_loss(
            output["expert_values"],
            output["mask"],
        ),
        "balance": (
            _balance_loss(output["positive_gate"], output["mask"])
            + _balance_loss(output["negative_gate"], output["mask"])
        )
        / 2,
        "activation_sparsity": (
            _activation_sparsity_loss(
                output["positive_gate"],
                output["mask"],
            )
            + _activation_sparsity_loss(
                output["negative_gate"],
                output["mask"],
            )
        )
        / 2,
    }


def compute_training_loss(model, features, labels):
    risk_output = model.pos_mlp_mil.forward_train(**features)
    risk_losses = _branch_losses(risk_output, labels)
    safety_output = model.neg_mlp_mil.forward_train(**features)
    safety_losses = _branch_losses(safety_output, 1 - labels)
    losses = {
        name: (risk_losses[name] + safety_losses[name]) / 2
        for name in risk_losses
    }
    total = sum(losses[name] * LOSS_WEIGHTS[name] for name in losses)
    prediction = risk_output["video_logit"] - safety_output["video_logit"]
    return total, prediction, losses


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_device(batch, device):
    return {
        name: value.to(device) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


def _model_features(batch):
    return {
        name: batch[name]
        for name in (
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


def _parameter_groups(model):
    groups = []
    seen = set()
    for _, module in model.named_modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if parameter in seen:
                continue
            seen.add(parameter)
            weight_decay = 0.0 if (
                parameter_name == "bias"
                or parameter.ndim == 1
                or isinstance(module, nn.Embedding)
            ) else 0.01
            groups.append(
                {
                    "params": [parameter],
                    "lr": 0.002,
                    "weight_decay": weight_decay,
                }
            )
    return groups


class LinearWarmupScheduler(_LRScheduler):
    def __init__(self, optimizer, successor):
        self.successor = successor
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch >= 5:
            return self.successor.get_last_lr()
        if self.last_epoch == 0:
            return [1e-5 for _ in self.base_lrs]
        return [learning_rate * self.last_epoch / 5 for learning_rate in self.base_lrs]

    def step(self, epoch=None):
        if self.last_epoch >= 5:
            self.successor.step(epoch)
            self._last_lr = self.successor.get_last_lr()
        else:
            super().step(epoch)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    labels = []
    probabilities = []
    for batch in data_loader:
        batch = _to_device(batch, device)
        logits, _, _ = model(**_model_features(batch))
        labels.extend(batch["label"].cpu().numpy())
        probabilities.extend(torch.sigmoid(logits).cpu().numpy())
    auroc = roc_auc_score(labels, probabilities)
    auprc = average_precision_score(labels, probabilities)
    return auroc, auprc


def train_model(
    train_dataset,
    validation_dataset,
    seed,
    device,
    epochs=50,
    batch_size=20,
):
    _set_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = DualBranchMIL().to(device)
    optimizer = torch.optim.AdamW(
        _parameter_groups(model),
        lr=0.002,
        betas=(0.9, 0.999),
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        float(epochs),
    )
    scheduler = LinearWarmupScheduler(optimizer, cosine)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_samples,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_samples,
    )
    best_score = -math.inf
    best_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            batch = add_feature_noise(_to_device(batch, device))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                loss, _, _ = compute_training_loss(
                    model,
                    _model_features(batch),
                    batch["label"],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 50.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        scheduler.step()
        auroc, auprc = evaluate(model, validation_loader, device)
        score = (auroc + auprc) / 2
        if score > best_score:
            best_score = score
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        print(
            f"epoch {epoch + 1:02d}/{epochs} "
            f"loss={epoch_loss / len(train_loader):.4f} "
            f"val_auroc={auroc:.4f} val_auprc={auprc:.4f}"
        )

    return best_state


def _read_manifest(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _load_samples(rows, feature_directory, split):
    return [
        {
            "case_id": row["case_id"],
            "label": float(row["label"]),
            "features": load_feature_file(
                feature_directory / f"{row['case_id']}.npz"
            ),
        }
        for row in rows
        if row["split"] == split
    ]


def train_ensemble(
    manifest_path,
    feature_directory,
    output_path,
    seeds,
    device,
    epochs=50,
    batch_size=20,
):
    rows = _read_manifest(manifest_path)
    folds = []

    for fold_id in range(5):
        activity = "fold012" if fold_id < 3 else "fold34"
        fold_rows = [
            row for row in rows if int(row["fold"]) == fold_id
        ]
        directory = Path(feature_directory) / activity
        training_samples = _load_samples(fold_rows, directory, "train")
        validation_samples = _load_samples(fold_rows, directory, "val")
        normalizer = compute_normalizer(
            [sample["features"] for sample in training_samples]
        )
        training_dataset = PrognosisDataset(
            training_samples,
            normalizer,
        )
        validation_dataset = PrognosisDataset(
            validation_samples,
            normalizer,
        )
        del training_samples, validation_samples

        models = []
        for seed in seeds:
            print(f"fold={fold_id} seed={seed}")
            models.append(
                train_model(
                    training_dataset,
                    validation_dataset,
                    seed,
                    device,
                    epochs,
                    batch_size,
                )
            )
        folds.append(
            {
                "fold": fold_id,
                "activity": activity,
                "normalizer": normalizer,
                "models": models,
            }
        )

    checkpoint = {
        "config": checkpoint_config(),
        "folds": folds,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    return checkpoint
