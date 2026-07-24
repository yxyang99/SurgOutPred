from collections import deque

import cv2
import numpy as np
import torch


CLIP_WINDOW = 61
CLIP_INDICES = tuple(range(0, CLIP_WINDOW, 4))
INPUT_SIZE = 224


def iter_video_clips(video_path):
    """Yield one 16-frame clip for every second of video.

    The sampling rule is frozen to the original pipeline: create a 61-frame
    source window every second and select frames 0, 4, ..., 60.
    """
    capture = cv2.VideoCapture(str(video_path))
    fps = int(round(capture.get(cv2.CAP_PROP_FPS)))
    window = deque(maxlen=CLIP_WINDOW)
    frame_index = 0
    next_window_end = CLIP_WINDOW - 1

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        window.append(frame)
        if frame_index == next_window_end:
            frames = list(window)
            clip = [
                cv2.resize(
                    cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB),
                    (INPUT_SIZE, INPUT_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )
                for index in CLIP_INDICES
            ]
            clip = np.stack(clip).transpose(0, 3, 1, 2)
            yield (frame_index - CLIP_WINDOW + 1) // fps, torch.from_numpy(clip)
            next_window_end += fps

        frame_index += 1

    capture.release()


def iter_clip_batches(video_path, batch_size):
    times = []
    clips = []

    for time_sec, clip in iter_video_clips(video_path):
        times.append(time_sec)
        clips.append(clip)
        if len(clips) == batch_size:
            yield times, torch.stack(clips)
            times = []
            clips = []

    if clips:
        yield times, torch.stack(clips)
