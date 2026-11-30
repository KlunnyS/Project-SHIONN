"""Lightweight screenshot-only cube center detector."""

import cv2
import numpy as np
import torch
from torch import nn


IMAGE_SIZE = (640, 360)
STRIDE = 4


def screenshot_tensor(screenshot):
    image = cv2.resize(screenshot, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    bgr = image.astype(np.float32) / 255
    blue, green, red = cv2.split(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    contrast = gray - cv2.GaussianBlur(gray, (0, 0), 2)
    features = cv2.merge((gray, (blue - green) * 4, (green - red) * 4, contrast * 4))
    return torch.from_numpy(np.ascontiguousarray(features.transpose(2, 0, 1)))


class CubeHeatmap(nn.Module):
    """Return one visibility logit per image cell without any position inputs."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, 12, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(12, 20, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(20, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 1, 1),
        )

    def forward(self, images):
        return self.layers(images).squeeze(1)

    @torch.inference_mode()
    def locate(self, screenshot):
        tensor = screenshot_tensor(screenshot).unsqueeze(0).to(next(self.parameters()).device)
        scores = self(tensor)[0].sigmoid()
        cell = int(scores.argmax())
        y, x = divmod(cell, scores.shape[1])
        return float(scores[y, x]), x * STRIDE / IMAGE_SIZE[0], y * STRIDE / IMAGE_SIZE[1]


class ExtentCubeHeatmap(CubeHeatmap):
    """Predict apparent width alongside the center heatmap."""

    def __init__(self):
        super().__init__()
        self.extent = nn.Conv2d(24, 1, 1)

    def maps(self, images):
        features = self.layers[:-1](images)
        return self.layers[-1](features).squeeze(1), self.extent(features).squeeze(1)

    def forward(self, images):
        return self.maps(images)[0]

    @torch.inference_mode()
    def observe(self, screenshot, *, min_y=0.0, max_y=1.0):
        tensor = screenshot_tensor(screenshot).unsqueeze(0).to(next(self.parameters()).device)
        heat, width = self.maps(tensor)
        scores = heat[0].sigmoid()
        if min_y:
            # Choose the next peak from the permitted image region.
            scores[:int(scores.shape[0] * min_y)] = -torch.inf
        if max_y < 1.0:
            scores[int(scores.shape[0] * max_y):] = -torch.inf
        y, x = divmod(int(scores.argmax()), scores.shape[1])
        return (
            float(scores[y, x]), x * STRIDE / IMAGE_SIZE[0],
            y * STRIDE / IMAGE_SIZE[1], float(width[0, y, x].sigmoid()),
        )

    def locate(self, screenshot):
        return self.observe(screenshot)[:3]
