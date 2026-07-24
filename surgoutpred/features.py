from collections import defaultdict
import math

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


INSTANCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.7
MAX_INSTANCES = 5
TRACK_MAX_AGE = 30
TRACK_THRESHOLD = 0.8
TRACK_WEIGHTS = {
    "loc": 0.15,
    "iou": 0.4,
    "shape": 0.1,
    "size": 0.1,
    "angular": 0.25,
}


def entropy_confidence(logits):
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(-1)
    return 1.0 - entropy / math.log(logits.shape[-1])


def instrument_to_logit(probabilities):
    background = 1.0 - probabilities.sum(axis=-1, keepdims=True)
    probabilities = np.concatenate([probabilities, background], axis=-1)
    probabilities = np.clip(probabilities, 1e-6, 1.0)
    return np.log(probabilities[..., :-1] / probabilities[..., -1:])


def action_to_logit(probabilities):
    probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    return np.log(probabilities / (1.0 - probabilities))


def _mask_iou(mask_a, mask_b):
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return intersection / union


def filter_detections(detections):
    detections = [
        detection
        for detection in detections
        if detection["score"] > INSTANCE_THRESHOLD
    ]
    detections.sort(key=lambda detection: detection["score"], reverse=True)

    kept = []
    for detection in detections:
        if all(
            _mask_iou(detection["mask"], previous["mask"]) <= NMS_THRESHOLD
            for previous in kept
        ):
            kept.append(detection)

    return kept[:MAX_INSTANCES]


def _bbox_iou(bbox_a, bbox_b):
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    return intersection / (area_a + area_b - intersection)


def _orientation_difference(previous, current):
    difference = current - previous
    while difference <= -180:
        difference += 360
    while difference > 180:
        difference -= 360
    return difference


def _static_features(detection):
    x1, y1, x2, y2 = detection["bbox"]
    mask = detection["mask"].astype(np.uint8)
    moments = cv2.moments(mask)
    area = moments["m00"]
    centroid = (moments["m10"] / area, moments["m01"] / area)
    orientation = math.degrees(
        0.5
        * np.arctan2(
            2 * moments["mu11"],
            moments["mu20"] - moments["mu02"],
        )
    )
    hu = cv2.HuMoments(moments)
    hu = -np.copysign(1.0, hu) * np.log10(np.abs(hu) + 1e-7)

    return {
        "bbox_center_wh": (
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            x2 - x1,
            y2 - y1,
        ),
        "mask_area": area,
        "mask_centroid": centroid,
        "mask_orientation": orientation,
        "hu_moments": hu.flatten(),
    }


def _dynamic_features(current, previous):
    current_static = current["static"]
    previous_static = previous["static"]
    bbox_change = (
        np.asarray(current_static["bbox_center_wh"])
        - np.asarray(previous_static["bbox_center_wh"])
    )
    centroid_change = (
        np.asarray(current_static["mask_centroid"])
        - np.asarray(previous_static["mask_centroid"])
    )
    orientation_change = _orientation_difference(
        previous_static["mask_orientation"],
        current_static["mask_orientation"],
    )

    difference = cv2.bitwise_xor(
        current["mask"].astype(np.uint8),
        previous["mask"].astype(np.uint8),
    )
    union = cv2.bitwise_or(
        current["mask"].astype(np.uint8),
        previous["mask"].astype(np.uint8),
    )
    components, _ = cv2.connectedComponents(difference)

    return {
        "bbox_change": bbox_change,
        "centroid_change": centroid_change,
        "orientation_change": orientation_change,
        "mask_diff_jaccard": cv2.countNonZero(difference) / cv2.countNonZero(union),
        "mask_diff_components": components - 1,
    }


def _matching_cost(previous, current):
    height, width = current["mask"].shape
    diagonal = math.sqrt(width**2 + height**2)
    image_center = np.asarray([width / 2, height / 2])
    previous_centroid = np.asarray(previous["static"]["mask_centroid"])
    current_centroid = np.asarray(current["static"]["mask_centroid"])

    loc = np.linalg.norm(previous_centroid - current_centroid) / diagonal
    iou = 1.0 - _bbox_iou(previous["bbox"], current["bbox"])

    previous_hu = previous["static"]["hu_moments"]
    current_hu = current["static"]["hu_moments"]
    shape = 1.0 - np.dot(previous_hu, current_hu) / (
        np.linalg.norm(previous_hu) * np.linalg.norm(current_hu)
    )

    previous_area = previous["static"]["mask_area"]
    current_area = current["static"]["mask_area"]
    size = abs(previous_area - current_area) / max(previous_area, current_area)

    previous_vector = previous_centroid - image_center
    current_vector = current_centroid - image_center
    angle = math.atan2(previous_vector[1], previous_vector[0])
    angle -= math.atan2(current_vector[1], current_vector[0])
    while angle <= -math.pi:
        angle += 2 * math.pi
    while angle > math.pi:
        angle -= 2 * math.pi
    angular = abs(angle) / math.pi

    return (
        TRACK_WEIGHTS["loc"] * loc
        + TRACK_WEIGHTS["iou"] * iou
        + TRACK_WEIGHTS["shape"] * shape
        + TRACK_WEIGHTS["size"] * size
        + TRACK_WEIGHTS["angular"] * angular
    )


class InstanceTracker:
    def __init__(self):
        self.history = defaultdict(dict)
        self.frame_index = -1
        self.next_track_id = 0

    def update(self, detections):
        self.frame_index += 1
        by_class = defaultdict(list)
        for detection in filter_detections(detections):
            detection = dict(detection)
            detection["static"] = _static_features(detection)
            by_class[detection["class_id"]].append(detection)

        tracked = []
        class_ids = set(by_class) | set(self.history)
        for class_id in class_ids:
            class_history = self.history[class_id]
            active_ids = [
                track_id
                for track_id, item in class_history.items()
                if self.frame_index - item["frame_index"] <= TRACK_MAX_AGE
            ]
            active = [class_history[track_id]["detection"] for track_id in active_ids]
            current = by_class[class_id]

            matches = []
            unmatched_current = set(range(len(current)))
            if active and current:
                costs = np.asarray(
                    [
                        [_matching_cost(previous, detection) for detection in current]
                        for previous in active
                    ]
                )
                rows, columns = linear_sum_assignment(costs)
                matches = [
                    (row, column)
                    for row, column in zip(rows, columns)
                    if costs[row, column] < TRACK_THRESHOLD
                ]
                unmatched_current -= {column for _, column in matches}

            for previous_index, current_index in matches:
                track_id = active_ids[previous_index]
                detection = current[current_index]
                detection["track_id"] = track_id
                detection["dynamic"] = _dynamic_features(
                    detection,
                    class_history[track_id]["detection"],
                )
                class_history[track_id] = {
                    "detection": detection,
                    "frame_index": self.frame_index,
                }
                tracked.append(detection)

            for current_index in unmatched_current:
                detection = current[current_index]
                track_id = self.next_track_id
                self.next_track_id += 1
                detection["track_id"] = track_id
                detection["dynamic"] = {
                    "bbox_change": np.zeros(4),
                    "centroid_change": np.zeros(2),
                    "orientation_change": 0.0,
                    "mask_diff_jaccard": 0.0,
                    "mask_diff_components": 0,
                }
                class_history[track_id] = {
                    "detection": detection,
                    "frame_index": self.frame_index,
                }
                tracked.append(detection)

            expired = [
                track_id
                for track_id, item in class_history.items()
                if self.frame_index - item["frame_index"] > TRACK_MAX_AGE
            ]
            for track_id in expired:
                del class_history[track_id]

        return tracked


def _instance_vector(detection):
    static = detection["static"]
    dynamic = detection["dynamic"]
    height, width = detection["mask"].shape

    bbox = np.asarray(static["bbox_center_wh"], dtype=np.float32)
    bbox /= np.asarray([width, height, width, height], dtype=np.float32)
    area = np.asarray([static["mask_area"] / (height * width)], dtype=np.float32)
    centroid = np.asarray(static["mask_centroid"], dtype=np.float32)
    centroid /= np.asarray([width, height], dtype=np.float32)
    orientation = np.deg2rad(static["mask_orientation"])
    orientation = np.asarray([np.cos(orientation), np.sin(orientation)])
    hu = np.asarray(static["hu_moments"], dtype=np.float32)
    hu[1:] /= 7.0

    bbox_change = np.asarray(dynamic["bbox_change"], dtype=np.float32)
    bbox_change /= np.asarray([width, height, width, height], dtype=np.float32)
    centroid_change = np.asarray(dynamic["centroid_change"], dtype=np.float32)
    centroid_change /= np.asarray([width, height], dtype=np.float32)
    orientation_change = np.asarray(
        [dynamic["orientation_change"] / 180.0],
        dtype=np.float32,
    )
    mask_difference = np.asarray(
        [
            dynamic["mask_diff_jaccard"],
            np.log1p(dynamic["mask_diff_components"]) / 4.0,
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            detection["instrument"],
            detection["action"],
            bbox,
            area,
            centroid,
            orientation,
            hu,
            bbox_change,
            centroid_change,
            orientation_change,
            mask_difference,
        ]
    ).astype(np.float32)


class FeatureSequence:
    def __init__(self):
        self.tracker = InstanceTracker()
        self.times = []
        self.visual = []
        self.phase = []
        self.step = []
        self.scores = []
        self.instances = []
        self.instance_masks = []

    def append(self, time_sec, visual, phase, step, detections):
        tracked = self.tracker.update(detections)
        scores = np.zeros(MAX_INSTANCES, dtype=np.float32)
        instances = np.zeros((MAX_INSTANCES, 46), dtype=np.float32)
        mask = np.ones(MAX_INSTANCES, dtype=bool)

        for index, detection in enumerate(tracked[:MAX_INSTANCES]):
            scores[index] = detection["score"]
            instances[index] = _instance_vector(detection)
            mask[index] = False

        self.times.append(time_sec)
        self.visual.append(visual)
        self.phase.append(phase)
        self.step.append(step)
        self.scores.append(scores)
        self.instances.append(instances)
        self.instance_masks.append(mask)

    def arrays(self):
        phase = np.stack(self.phase).astype(np.float32)
        step = np.stack(self.step).astype(np.float32)
        scores = np.stack(self.scores).astype(np.float32)
        instance_mask = np.stack(self.instance_masks)
        valid_count = (~instance_mask).sum(axis=-1)
        instrument_confidence = (
            np.where(instance_mask, 0.0, scores).sum(axis=-1)
            / (valid_count + 1e-6)
        )

        return {
            "times": np.asarray(self.times),
            "visual": np.stack(self.visual).astype(np.float32),
            "phase": phase,
            "step": step,
            "phase_confidence": entropy_confidence(torch.from_numpy(phase)).numpy(),
            "step_confidence": entropy_confidence(torch.from_numpy(step)).numpy(),
            "instrument_confidence": instrument_confidence.astype(np.float32),
            "instance_scores": scores,
            "instances": np.stack(self.instances).astype(np.float32),
            "instance_mask": instance_mask,
        }


def normalize_features(features, normalizer):
    means = normalizer["mean"]
    stds = normalizer["std"]
    output = dict(features)

    output["visual"] = (
        features["visual"] - means["mae_feature"]
    ) / stds["mae_feature"]
    output["phase"] = (
        features["phase"] - means["phase_pred"]
    ) / stds["phase_pred"]
    output["step"] = (
        features["step"] - means["step_pred"]
    ) / stds["step_pred"]

    instances = features["instances"].copy()
    mask = features["instance_mask"]
    instrument = instrument_to_logit(instances[..., :7])
    action = action_to_logit(instances[..., 7:21])
    geometry = instances[..., 21:]
    instrument_normalized = (
        instrument - means["processed_instance_instrument"]
    ) / stds["processed_instance_instrument"]
    action_normalized = (
        action - means["processed_instance_action"]
    ) / stds["processed_instance_action"]
    geometry_normalized = (
        geometry - means["processed_instance_feature"]
    ) / stds["processed_instance_feature"]
    instrument_normalized[mask] = instrument[mask]
    action_normalized[mask] = action[mask]
    geometry_normalized[mask] = geometry[mask]
    instances = np.concatenate(
        [instrument_normalized, action_normalized, geometry_normalized],
        axis=-1,
    )
    output["instances"] = instances.astype(np.float32)

    return output
