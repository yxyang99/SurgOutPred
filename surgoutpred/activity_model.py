import numpy as np
import torch
import torch.nn.functional as F

from .features import FeatureSequence
from .video import iter_clip_batches


PIXEL_MEAN = torch.tensor([123.675, 116.280, 103.530])
PIXEL_STD = torch.tensor([58.395, 57.120, 57.375])
TOPK_PER_CLIP = 100
NUM_INSTRUMENTS = 7


def _boxes_from_masks(masks):
    boxes = []
    for mask in masks:
        y, x = torch.where(mask)
        if len(x):
            boxes.append(
                torch.tensor(
                    [x[0], y[0], x[-1] + 1, y[-1] + 1],
                    device=mask.device,
                )
            )
        else:
            boxes.append(torch.zeros(4, device=mask.device))
    return torch.stack(boxes)


def _detections(class_logits, mask_logits):
    instrument_scores = torch.softmax(
        class_logits[:, : NUM_INSTRUMENTS + 1],
        dim=-1,
    )[:, :-1]
    action_scores = torch.sigmoid(
        class_logits[:, NUM_INSTRUMENTS + 1 :]
    )
    selected_scores, selected_indices = instrument_scores.flatten().topk(
        TOPK_PER_CLIP,
        sorted=False,
    )
    query_indices = selected_indices // NUM_INSTRUMENTS
    selected_masks = mask_logits[query_indices]
    binary_masks = selected_masks > 0
    mask_scores = (
        selected_masks.sigmoid().flatten(1)
        * binary_masks.flatten(1)
    ).sum(1) / (binary_masks.flatten(1).sum(1) + 1e-6)
    scores = selected_scores * mask_scores
    instrument_distributions = (
        selected_scores.unsqueeze(-1)
        * instrument_scores[query_indices]
        * mask_scores.unsqueeze(-1)
    )
    action_distributions = (
        selected_scores.unsqueeze(-1)
        * action_scores[query_indices]
        * mask_scores.unsqueeze(-1)
    )
    boxes = _boxes_from_masks(binary_masks)

    output = []
    for index in range(len(scores)):
        output.append(
            {
                "bbox": boxes[index].cpu().numpy().astype(np.float32),
                "class_id": int(instrument_distributions[index].argmax()),
                "score": float(scores[index]),
                "mask": binary_masks[index].cpu().numpy(),
                "instrument": instrument_distributions[index].cpu().numpy(),
                "action": action_distributions[index].cpu().numpy(),
            }
        )
    return output


def extract_activity_features(
    video_path,
    checkpoint_path,
    device,
    batch_size=8,
):
    model = torch.jit.load(str(checkpoint_path), map_location=device)
    model.eval()
    return extract_activity_features_with_model(
        video_path,
        model,
        device,
        batch_size,
    )


def extract_activity_features_with_model(
    video_path,
    model,
    device,
    batch_size=8,
):
    sequence = FeatureSequence()
    mean = PIXEL_MEAN.view(1, 1, 3, 1, 1).to(device)
    std = PIXEL_STD.view(1, 1, 3, 1, 1).to(device)

    for times, clips in iter_clip_batches(video_path, batch_size):
        clips = clips.to(device=device, dtype=torch.float32)
        clips = (clips - mean) / std
        with torch.inference_mode():
            visual, phase, step, class_logits, mask_logits = model(clips)
        mask_logits = F.interpolate(
            mask_logits,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )

        for index, time_sec in enumerate(times):
            sequence.append(
                time_sec,
                visual[index].cpu().numpy(),
                phase[index].cpu().numpy(),
                step[index].cpu().numpy(),
                _detections(class_logits[index], mask_logits[index]),
            )

    return sequence.arrays()
