import numpy as np
import torch

import surgoutpred.activity_model as activity_module
from surgoutpred.activity_model import extract_activity_features
from surgoutpred.prognosis_model import DualBranchMIL, run_prognosis_folds


class FakeActivityModel:
    def eval(self):
        return self

    def __call__(self, clips):
        batch = clips.shape[0]
        visual = torch.zeros(batch, 768)
        phase = torch.zeros(batch, 11)
        step = torch.zeros(batch, 21)
        classes = torch.full((batch, 100, 22), -10.0)
        classes[:, 0, 0] = 10.0
        masks = torch.full((batch, 100, 56, 56), -10.0)
        masks[:, 0, 10:20, 10:20] = 10.0
        return visual, phase, step, classes, masks


def test_activity_feature_extraction(monkeypatch):
    monkeypatch.setattr(
        activity_module.torch.jit,
        "load",
        lambda *args, **kwargs: FakeActivityModel(),
    )
    monkeypatch.setattr(
        activity_module,
        "iter_clip_batches",
        lambda *args, **kwargs: [([0], torch.zeros(1, 16, 3, 224, 224))],
    )

    features = extract_activity_features(
        "video.mp4",
        "activity.pth",
        "cpu",
        batch_size=1,
    )
    assert features["visual"].shape == (1, 768)
    assert features["instances"].shape == (1, 5, 46)
    assert not features["instance_mask"][0, 0]


def test_prognosis_fold_inference():
    features = {
        "times": np.asarray([0]),
        "visual": np.zeros((1, 768), dtype=np.float32),
        "phase": np.zeros((1, 11), dtype=np.float32),
        "step": np.zeros((1, 21), dtype=np.float32),
        "phase_confidence": np.zeros(1, dtype=np.float32),
        "step_confidence": np.zeros(1, dtype=np.float32),
        "instrument_confidence": np.ones(1, dtype=np.float32),
        "instance_scores": np.ones((1, 5), dtype=np.float32),
        "instances": np.zeros((1, 5, 46), dtype=np.float32),
        "instance_mask": np.zeros((1, 5), dtype=bool),
    }
    features["instances"][..., :7] = 0.05
    features["instances"][..., 7:21] = 0.5

    mean = {
        "mae_feature": np.zeros(768, dtype=np.float32),
        "phase_pred": np.zeros(11, dtype=np.float32),
        "step_pred": np.zeros(21, dtype=np.float32),
        "processed_instance_instrument": np.zeros(7, dtype=np.float32),
        "processed_instance_action": np.zeros(14, dtype=np.float32),
        "processed_instance_feature": np.zeros(25, dtype=np.float32),
    }
    std = {key: np.ones_like(value) for key, value in mean.items()}
    checkpoint = {
        "folds": [
            {
                "normalizer": {"mean": mean, "std": std},
                "models": [DualBranchMIL().state_dict()],
            }
        ]
    }

    probabilities, risk, safety = run_prognosis_folds(
        features,
        checkpoint,
        [0],
        "cpu",
    )
    assert len(probabilities) == 1
    assert risk[0].shape == (1,)
    assert safety[0].shape == (1,)
