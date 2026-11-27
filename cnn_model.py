"""Compact multi-channel 1D CNN and batched CPU inference."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))

import numpy as np
import torch
from torch import nn


class SeizureCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, windows):
        return self.network(windows).squeeze(-1)


def predict_cnn(network, windows, batch_size=128):
    network.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(windows[start:start + batch_size], dtype=np.float32))
            probabilities.append(torch.sigmoid(network(batch)).numpy())
    return np.concatenate(probabilities)


def load_cnn(path):
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    network = SeizureCNN(len(checkpoint['channels']))
    network.load_state_dict(checkpoint['state_dict'])
    network.eval()
    return network, checkpoint
