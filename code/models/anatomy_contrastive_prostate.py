#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prostate-specific structural projection and contrastive objectives.

The projector estimates a centroid and radial scale from a binary prostate
mask. It preserves an inner region and applies a radial logarithmic mapping to
the surrounding area. Original and projected views provide paired anatomy
representations during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class AnatomyContrastiveLoss(nn.Module):
    """Contrast original and projected anatomy representations."""
    def __init__(self, temperature=0.1, use_hard_negatives=True):
        super().__init__()
        self.temperature = temperature
        self.use_hard_negatives = use_hard_negatives

    def forward(self, a_feat_original, a_feat_projected, labels=None):
        batch_size = a_feat_original.size(0)

        a_feat_original = F.adaptive_avg_pool2d(a_feat_original, 1).view(batch_size, -1)
        a_feat_projected = F.adaptive_avg_pool2d(a_feat_projected, 1).view(batch_size, -1)

        a_feat_original = F.normalize(a_feat_original, dim=1)
        a_feat_projected = F.normalize(a_feat_projected, dim=1)

        all_features = torch.cat([a_feat_original, a_feat_projected], dim=0)
        similarity_matrix = torch.mm(all_features, all_features.t()) / self.temperature

        mask = torch.eye(2 * batch_size, device=a_feat_original.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, float('-inf'))

        labels_contrastive = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=a_feat_original.device),
            torch.arange(0, batch_size, device=a_feat_original.device)
        ], dim=0)

        loss = F.cross_entropy(similarity_matrix, labels_contrastive)

        return loss


class ProstateCenteredProjector:
    """Mask-guided radial projector centered on the prostate centroid.

    The protected inner radius is ``inner_ratio`` times the estimated prostate
    radial scale. Points outside that radius follow a logarithmic radial map.
    """

    def __init__(self, ball_curve=0.5, inner_ratio=0.4, img_size=384):
        self.ball_curve = ball_curve
        self.inner_ratio = inner_ratio
        self.img_size = img_size
        self._cached_maps = None
        self._cached_params = None

    def find_prostate_centroid_and_radius(self, mask):
        """Estimate the prostate centroid and 95th-percentile radial scale."""
        if isinstance(mask, Image.Image):
            mask = np.array(mask)

        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        if len(mask.shape) == 3:
            mask = mask[0]

        prostate_mask = (mask > 0.5).astype(np.uint8)

        if np.sum(prostate_mask) == 0:
            h, w = mask.shape
            return (w // 2, h // 2), min(h, w) // 8

        moments = cv2.moments(prostate_mask)
        if moments['m00'] > 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            y_coords, x_coords = np.where(prostate_mask > 0)
            if len(x_coords) > 0:
                cx = int(np.mean(x_coords))
                cy = int(np.mean(y_coords))
            else:
                h, w = mask.shape
                return (w // 2, h // 2), min(h, w) // 8

        y_coords, x_coords = np.where(prostate_mask > 0)
        if len(x_coords) > 0:
            distances = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
            radius = np.percentile(distances, 95)
        else:
            radius = 20

        return (cx, cy), radius

    def create_projection_maps(self, centroid, prostate_radius):
        """Create source-coordinate maps for the radial projection."""
        params = (centroid, prostate_radius)
        if self._cached_params == params and self._cached_maps is not None:
            return self._cached_maps

        cx, cy = centroid
        inner_radius = prostate_radius * self.inner_ratio
        max_radius = int(np.sqrt(cx**2 + cy**2 + (self.img_size - cx)**2 + (self.img_size - cy)**2) / 2)

        y, x = np.indices((self.img_size, self.img_size))

        r_target = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        theta = np.arctan2(y - cy, x - cx)

        r_source = np.zeros_like(r_target)

        inner_mask = r_target <= inner_radius
        r_source[inner_mask] = r_target[inner_mask]

        outer_mask = r_target > inner_radius
        if np.any(outer_mask):
            r_outer = r_target[outer_mask]

            t = (r_outer - inner_radius) / (max_radius - inner_radius + 1e-6)
            t = np.clip(t, 0, 1)

            k = self.ball_curve * 3.0
            if k < 1e-6:
                k = 1e-6

            log_t = np.log(1.0 + k * t) / np.log(1.0 + k)

            r_source[outer_mask] = inner_radius + (max_radius - inner_radius) * log_t

        r_source = np.clip(r_source, 0, max_radius * 0.95)

        x_source = cx + r_source * np.cos(theta)
        y_source = cy + r_source * np.sin(theta)

        self._cached_params = params
        self._cached_maps = (x_source.astype(np.float32), y_source.astype(np.float32))

        return self._cached_maps

    def project_image(self, image, mask, return_label=False):
        """Project one image and optionally its segmentation mask."""
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        elif isinstance(image, torch.Tensor):
            img_array = image.cpu().numpy()
            if img_array.shape[0] == 1:
                img_array = img_array[0]
            elif img_array.shape[0] == 3:
                img_array = np.transpose(img_array, (1, 2, 0))
        else:
            img_array = image

        if isinstance(mask, Image.Image):
            mask_array = np.array(mask)
        elif isinstance(mask, torch.Tensor):
            mask_array = mask.cpu().numpy()
        else:
            mask_array = mask

        centroid, prostate_radius = self.find_prostate_centroid_and_radius(mask_array)

        x_source, y_source = self.create_projection_maps(centroid, prostate_radius)

        if len(img_array.shape) == 3:
            proj_image = cv2.remap(img_array, x_source, y_source, cv2.INTER_LINEAR)
        else:
            proj_image = cv2.remap(img_array, x_source, y_source, cv2.INTER_LINEAR)

        if isinstance(image, Image.Image):
            proj_image = Image.fromarray(proj_image)
        elif isinstance(image, torch.Tensor):
            if len(proj_image.shape) == 2:
                proj_image = torch.from_numpy(proj_image).unsqueeze(0).float()
            else:
                proj_image = torch.from_numpy(np.transpose(proj_image, (2, 0, 1))).float()

        if return_label:
            proj_label = cv2.remap(mask_array, x_source, y_source, cv2.INTER_NEAREST)
            return proj_image, proj_label

        return proj_image

    def project_batch(self, images, masks):
        """Project a batch of images using their corresponding masks."""
        if torch.is_tensor(images):
            batch_size = images.size(0)
            proj_images = []

            for i in range(batch_size):
                img_np = images[i].cpu().numpy()
                if img_np.shape[0] == 1:
                    img_np = img_np[0]

                mask_np = masks[i].cpu().numpy()
                if len(mask_np.shape) == 3:
                    mask_np = mask_np[0]

                proj_img = self.project_image(img_np, mask_np)
                if isinstance(proj_img, np.ndarray):
                    if len(proj_img.shape) == 2:
                        proj_img = torch.from_numpy(proj_img).unsqueeze(0).float()
                    else:
                        proj_img = torch.from_numpy(proj_img).float()
                proj_images.append(proj_img)

            return torch.stack(proj_images).to(images.device)
        else:
            proj_images = []
            for img, mask in zip(images, masks):
                proj_img = self.project_image(img, mask)
                proj_images.append(proj_img)
            return proj_images


class AnatomyConsistencyLoss(nn.Module):
    """
    解剖一致性损失

    确保原始图像和投影图像在解剖特征上保持一致
    """
    def __init__(self, loss_type='l1'):
        super().__init__()
        if loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss_fn = nn.MSELoss()
        else:
            self.loss_fn = nn.L1Loss()

    def forward(self, a_feat_original, a_feat_projected):
        return self.loss_fn(a_feat_original, a_feat_projected)


class MultiViewAnatomyContrastive(nn.Module):
    """
    多视角解剖对比学习

    结合对比损失和一致性损失
    """
    def __init__(self, temperature=0.1, consistency_weight=0.5):
        super().__init__()
        self.contrastive_loss = AnatomyContrastiveLoss(temperature=temperature)
        self.consistency_loss = AnatomyConsistencyLoss(loss_type='l1')
        self.consistency_weight = consistency_weight

    def forward(self, a_feat_original, a_feat_projected, labels=None):
        contrastive = self.contrastive_loss(a_feat_original, a_feat_projected, labels)
        consistency = self.consistency_loss(a_feat_original, a_feat_projected)

        total_loss = contrastive + self.consistency_weight * consistency

        loss_dict = {
            'anatomy_contrastive': contrastive.item(),
            'anatomy_consistency': consistency.item(),
            'anatomy_total': total_loss.item()
        }

        return total_loss, loss_dict
