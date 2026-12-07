"""Small, unmodified-tensor summaries for the notebook's forward pipeline."""
import numpy as np
import torch

PIPELINE_VERSION = 1


def tensor_summary(tensor):
    values = tensor.detach().float()
    if values.ndim != 4 or values.shape[0] != 1:
        raise ValueError("Expected a single channel-first spatial tensor")
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite intermediate features")
    return {"shape": list(values.shape), "minimum": values.min().item(),
            "maximum": values.max().item(), "mean": values.mean().item(),
            "map": values[0].abs().mean(0).cpu().numpy()}


def scalar_preview(values):
    """Render a scalar field on a relative, explicitly labelled colour scale."""
    values = np.asarray(values, dtype=np.float32)
    low, high = float(values.min()), float(values.max())
    normalized = (values - low) / (high - low) if high > low else np.zeros_like(values)
    stops = np.array([0., .35, .7, 1.])
    palette = np.array([[39, 16, 68], [79, 111, 154], [104, 185, 150], [255, 242, 163]]) / 255
    return np.stack([np.interp(normalized, stops, palette[:, i]) for i in range(3)], axis=-1)
