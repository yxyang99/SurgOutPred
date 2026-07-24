import numpy as np
import torch

from surgoutpred.features import (
    FeatureSequence,
    action_to_logit,
    entropy_confidence,
    instrument_to_logit,
)
from surgoutpred.video import CLIP_INDICES


def test_frozen_clip_indices():
    assert CLIP_INDICES == tuple(range(0, 61, 4))
    assert len(CLIP_INDICES) == 16


def test_entropy_confidence():
    uniform = torch.zeros(2, 11)
    confident = torch.tensor([[20.0] + [0.0] * 10])
    assert torch.allclose(
        entropy_confidence(uniform),
        torch.zeros(2),
        atol=1e-6,
    )
    assert entropy_confidence(confident).item() > 0.99


def test_probability_to_logit():
    instrument = np.asarray([[[0.1] * 7]], dtype=np.float32)
    expected = np.log(np.asarray([0.1] * 7) / 0.3)
    np.testing.assert_allclose(
        instrument_to_logit(instrument)[0, 0],
        expected,
        atol=1e-6,
    )

    action = np.asarray([0.2, 0.5, 0.8], dtype=np.float32)
    np.testing.assert_allclose(
        action_to_logit(action),
        np.log(action / (1 - action)),
    )


def test_empty_instance_frame():
    sequence = FeatureSequence()
    sequence.append(
        0,
        np.zeros(768),
        np.zeros(11),
        np.zeros(21),
        [],
    )
    features = sequence.arrays()
    assert features["instances"].shape == (1, 5, 46)
    assert features["instance_mask"].all()
    assert features["instrument_confidence"].item() == 0.0
