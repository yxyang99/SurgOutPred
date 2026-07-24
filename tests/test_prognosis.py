import torch

from surgoutpred.prognosis_model import DualBranchMIL


def test_prognosis_shapes():
    time = 4
    model = DualBranchMIL().eval()
    inputs = {
        "visual": torch.randn(1, time, 768),
        "phase": torch.randn(1, time, 11),
        "step": torch.randn(1, time, 21),
        "instances": torch.randn(1, time, 5, 46),
        "instance_scores": torch.rand(1, time, 5),
        "instance_mask": torch.zeros(1, time, 5, dtype=torch.bool),
        "phase_confidence": torch.rand(1, time),
        "step_confidence": torch.rand(1, time),
        "instrument_confidence": torch.rand(1, time),
    }
    with torch.inference_mode():
        logit, risk, safety = model(**inputs)
    assert logit.shape == (1,)
    assert risk.shape == (1, time)
    assert safety.shape == (1, time)
