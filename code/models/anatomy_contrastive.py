#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sphere-projection and anatomy-contrastive learning utilities."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class AnatomyContrastiveLoss(nn.Module):
    """Contrastive loss for original and structurally transformed features."""
    def __init__(self, temperature=0.1, use_hard_negatives=True):
        super().__init__()
        self.temperature = temperature
        self.use_hard_negatives = use_hard_negatives
    
    def forward(self, a_feat_original, a_feat_projected, labels=None):
        """Compare original and projected anatomy features of shape ``B,C,H,W``."""
        batch_size = a_feat_original.size(0)
        
        a_feat_original = F.adaptive_avg_pool2d(a_feat_original, 1).view(batch_size, -1)
        a_feat_projected = F.adaptive_avg_pool2d(a_feat_projected, 1).view(batch_size, -1)
        
        a_feat_original = F.normalize(a_feat_original, dim=1)
        a_feat_projected = F.normalize(a_feat_projected, dim=1)
        
        pos_similarity = torch.sum(a_feat_original * a_feat_projected, dim=1) / self.temperature
        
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


class CupCenteredSphereProjector:
    """Optic-cup-centered sphere projector for structural augmentation."""
    def __init__(self, ball_curve=0.9, compression_power=2.0, img_size=256):
        self.ball_curve = ball_curve
        self.compression_power = compression_power
        self.img_size = img_size
        self._cached_maps = None
        self._cached_params = None
    
    def find_optic_cup_center_and_radius(self, mask):
        """Estimate the optic-cup center and radius from a training mask."""
        if isinstance(mask, Image.Image):
            mask = np.array(mask)
        
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        
        cup_mask = (mask == 255).astype(np.uint8)
        
        if np.sum(cup_mask) == 0:
            disc_mask = (mask == 127).astype(np.uint8)
            if np.sum(disc_mask) == 0:
                h, w = mask.shape
                return (w // 2, h // 2), min(h, w) // 8
            else:
                cup_mask = disc_mask
        
        moments = cv2.moments(cup_mask)
        if moments['m00'] > 0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
        else:
            y_coords, x_coords = np.where(cup_mask > 0)
            if len(x_coords) > 0:
                cx = int(np.mean(x_coords))
                cy = int(np.mean(y_coords))
            else:
                h, w = mask.shape
                return (w // 2, h // 2), min(h, w) // 8
        
        y_coords, x_coords = np.where(cup_mask > 0)
        if len(x_coords) > 0:
            distances = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
            radius = np.percentile(distances, 95)
        else:
            radius = 20
        
        return (cx, cy), radius
    
    def find_optic_disc_radius(self, mask, cup_center):
        """Estimate the optic-disc radius around the detected cup center."""
        if isinstance(mask, Image.Image):
            mask = np.array(mask)
        
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        
        disc_mask = ((mask == 127) | (mask == 255)).astype(np.uint8)
        
        if np.sum(disc_mask) == 0:
            return 60
        
        cx, cy = cup_center
        y_coords, x_coords = np.where(disc_mask > 0)
        
        if len(x_coords) > 0:
            distances = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
            disc_radius = np.percentile(distances, 95)
        else:
            disc_radius = 60
        
        return disc_radius
    
    def create_projection_maps(self, cup_center, cup_radius, disc_radius):
        """Create and cache inverse projection coordinate maps."""
        params = (cup_center, cup_radius, disc_radius)
        if self._cached_params == params and self._cached_maps is not None:
            return self._cached_maps
        
        cx, cy = cup_center
        max_radius = int(np.sqrt(cx**2 + cy**2 + (self.img_size - cx)**2 + (self.img_size - cy)**2) / 2)
        
        y, x = np.indices((self.img_size, self.img_size))
        
        r_target = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        theta = np.arctan2(y - cy, x - cx)
        
        r_source = np.zeros_like(r_target)
        
        cup_mask = r_target <= cup_radius
        r_source[cup_mask] = r_target[cup_mask]
        
        outer_mask = r_target > cup_radius
        if np.any(outer_mask):
            r_outer = r_target[outer_mask]
            
            t = (r_outer - cup_radius) / (max_radius - cup_radius + 1e-6)
            t = np.clip(t, 0, 1)
            
            k = self.ball_curve * 3.0
            if k < 1e-6:
                k = 1e-6
            
            log_t = np.log(1.0 + k * t) / np.log(1.0 + k)
            
            r_source[outer_mask] = cup_radius + (max_radius - cup_radius) * log_t
        
        r_source = np.clip(r_source, 0, max_radius * 0.95)
        
        x_source = cx + r_source * np.cos(theta)
        y_source = cy + r_source * np.sin(theta)
        
        self._cached_params = params
        self._cached_maps = (x_source.astype(np.float32), y_source.astype(np.float32))
        
        return self._cached_maps
    
    def project_image(self, image, mask, return_label=False):
        """Project an image and optionally its mask with the same coordinate map."""
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        if isinstance(mask, Image.Image):
            mask_array = np.array(mask)
        else:
            mask_array = mask
        
        cup_center, cup_radius = self.find_optic_cup_center_and_radius(mask_array)
        disc_radius = self.find_optic_disc_radius(mask_array, cup_center)
        
        x_source, y_source = self.create_projection_maps(cup_center, cup_radius, disc_radius)
        
        if len(img_array.shape) == 3:
            proj_image = cv2.remap(img_array, x_source, y_source, cv2.INTER_LINEAR)
        else:
            proj_image = cv2.remap(img_array, x_source, y_source, cv2.INTER_LINEAR)
        
        if isinstance(image, Image.Image):
            proj_image = Image.fromarray(proj_image)
        
        if return_label:
            proj_label = cv2.remap(mask_array, x_source, y_source, cv2.INTER_NEAREST)
            return proj_image, proj_label
        
        return proj_image
    
    def project_batch(self, images, masks):
        """Project a tensor batch or a list of PIL images and masks."""
        if torch.is_tensor(images):
            batch_size = images.size(0)
            proj_images = []
            
            for i in range(batch_size):
                img_np = images[i].permute(1, 2, 0).cpu().numpy()
                img_np = (img_np * 255).astype(np.uint8)
                
                mask_np = masks[i].cpu().numpy()
                if len(mask_np.shape) == 3:
                    mask_np = mask_np[0]
                
                proj_img = self.project_image(img_np, mask_np)
                proj_img_tensor = torch.from_numpy(np.array(proj_img)).permute(2, 0, 1).float() / 255.0
                proj_images.append(proj_img_tensor)
            
            return torch.stack(proj_images).to(images.device)
        else:
            proj_images = []
            for img, mask in zip(images, masks):
                proj_img = self.project_image(img, mask)
                proj_images.append(proj_img)
            return proj_images


class AnatomyConsistencyLoss(nn.Module):
    """Feature-consistency loss between original and projected views."""
    def __init__(self, loss_type='l1'):
        super().__init__()
        if loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss_fn = nn.MSELoss()
        else:
            self.loss_fn = nn.L1Loss()
    
    def forward(self, a_feat_original, a_feat_projected):
        """Compute consistency between original and projected anatomy features."""
        return self.loss_fn(a_feat_original, a_feat_projected)


class MultiViewAnatomyContrastive(nn.Module):
    """Combine anatomy-contrastive and feature-consistency objectives."""
    def __init__(self, temperature=0.1, consistency_weight=0.5):
        super().__init__()
        self.contrastive_loss = AnatomyContrastiveLoss(temperature=temperature)
        self.consistency_loss = AnatomyConsistencyLoss(loss_type='l1')
        self.consistency_weight = consistency_weight
    
    def forward(self, a_feat_original, a_feat_projected, labels=None):
        """Return the combined objective and its individual loss terms."""
        contrastive = self.contrastive_loss(a_feat_original, a_feat_projected, labels)
        consistency = self.consistency_loss(a_feat_original, a_feat_projected)
        
        total_loss = contrastive + self.consistency_weight * consistency
        
        loss_dict = {
            'anatomy_contrastive': contrastive.item(),
            'anatomy_consistency': consistency.item(),
            'anatomy_total': total_loss.item()
        }
        
        return total_loss, loss_dict
