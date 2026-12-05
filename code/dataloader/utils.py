# -*- coding: utf-8 -*-
"""Common data-loader utilities."""
import torch


def untransform(img, lt):
    """Undo ``Normalize_tf`` for visualization and return the label unchanged."""
    img = (img + 1.0) * 127.5
    img = torch.clamp(img, 0.0, 255.0)
    return img, lt
