"""Eight segment-midpoint frames and one tile per frame, as in the 4B run."""

import numpy as np
from PIL import Image
from decord import VideoReader, cpu
import torch
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode


def frame_indices(frame_count):
    if frame_count < 1:
        raise ValueError("The clip has no video frames.")
    interval = (frame_count - 1) / 8
    return [int(interval / 2 + np.round(interval * segment)) for segment in range(8)]


def load_video(path):
    video = VideoReader(path, ctx=cpu(0), num_threads=1)
    transform = T.Compose(
        [
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    indices = frame_indices(len(video))
    pixels = [
        transform(Image.fromarray(video[i].asnumpy()).convert("RGB").resize((448, 448)))
        for i in indices
    ]
    return torch.stack(pixels), [1] * len(indices)
