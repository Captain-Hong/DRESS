import torch
import math
import numbers
import random
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.ndimage import map_coordinates


def to_binary_label(pre_mask):
    mask = np.zeros((pre_mask.shape[0], pre_mask.shape[1], 1))
    mask[pre_mask >= 0.5] = 1
    return mask


class RandomCrop(object):
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, sample):
        img, mask = sample['image'], sample['label']

        if len(img.shape) == 3 and img.shape[0] == 1:
            img = img[0]
        if len(mask.shape) == 3 and mask.shape[0] == 1:
            mask = mask[0]

        h, w = img.shape
        th, tw = self.size

        if h < th or w < tw:
            pad_h = max(0, th - h)
            pad_w = max(0, tw - w)
            img = np.pad(img, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            h, w = img.shape

        if h == th and w == tw:
            sample['image'] = img[np.newaxis, ...]
            sample['label'] = mask[np.newaxis, ...]
            return sample

        x1 = random.randint(0, w - tw)
        y1 = random.randint(0, h - th)
        img = img[y1:y1 + th, x1:x1 + tw]
        mask = mask[y1:y1 + th, x1:x1 + tw]

        sample['image'] = img[np.newaxis, ...]
        sample['label'] = mask[np.newaxis, ...]
        return sample


class CenterCrop(object):
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if len(img.shape) == 3 and img.shape[0] == 1:
            img = img[0]
        if len(mask.shape) == 3 and mask.shape[0] == 1:
            mask = mask[0]

        h, w = img.shape
        th, tw = self.size
        x1 = int(round((w - tw) / 2.))
        y1 = int(round((h - th) / 2.))
        img = img[y1:y1 + th, x1:x1 + tw]
        mask = mask[y1:y1 + th, x1:x1 + tw]

        sample['image'] = img[np.newaxis, ...]
        sample['label'] = mask[np.newaxis, ...]
        return sample


class RandomFlip(object):
    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if random.random() < 0.5:
            img = np.flip(img, axis=-1).copy()
            mask = np.flip(mask, axis=-1).copy()
        if random.random() < 0.5:
            img = np.flip(img, axis=-2).copy()
            mask = np.flip(mask, axis=-2).copy()

        sample['image'] = img
        sample['label'] = mask
        return sample


class RandomRotate(object):
    def __init__(self, max_angle=15):
        self.max_angle = max_angle

    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if random.random() > 0.5:
            angle = random.uniform(-self.max_angle, self.max_angle)

            if len(img.shape) == 3 and img.shape[0] == 1:
                img_2d = img[0]
                mask_2d = mask[0] if mask.shape[0] == 1 else mask
            else:
                img_2d = img
                mask_2d = mask

            h, w = img_2d.shape
            center = (w // 2, h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)

            img_rot = cv2.warpAffine(img_2d, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask_rot = cv2.warpAffine(mask_2d.astype(np.float32), rot_mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            sample['image'] = img_rot[np.newaxis, ...]
            sample['label'] = mask_rot[np.newaxis, ...]
        return sample


class RandomScaleCrop(object):
    def __init__(self, size):
        self.size = size
        self.crop = RandomCrop(self.size)

    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if len(img.shape) == 3 and img.shape[0] == 1:
            img_2d = img[0]
            mask_2d = mask[0] if mask.shape[0] == 1 else mask
        else:
            img_2d = img
            mask_2d = mask

        if random.random() > 0.5:
            scale = random.uniform(0.85, 1.25)
            h, w = img_2d.shape
            new_h, new_w = int(h * scale), int(w * scale)

            img_scaled = cv2.resize(img_2d, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            mask_scaled = cv2.resize(mask_2d.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            sample['image'] = img_scaled[np.newaxis, ...]
            sample['label'] = mask_scaled[np.newaxis, ...]

        return self.crop(sample)


class ElasticTransform(object):
    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if random.random() > 0.5:
            if len(img.shape) == 3 and img.shape[0] == 1:
                img_2d = img[0]
                mask_2d = mask[0] if mask.shape[0] == 1 else mask
            else:
                img_2d = img
                mask_2d = mask

            shape = img_2d.shape
            alpha = shape[0] * 1.5
            sigma = shape[0] * 0.08

            random_state = np.random.RandomState(None)
            dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
            dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

            x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
            indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

            img_transformed = map_coordinates(img_2d, indices, order=1).reshape(shape)
            mask_transformed = map_coordinates(mask_2d, indices, order=0, mode='nearest').reshape(shape)

            sample['image'] = img_transformed[np.newaxis, ...]
            sample['label'] = mask_transformed[np.newaxis, ...]
        return sample


class GammaTransform(object):
    def __call__(self, sample):
        img = sample['image']

        if random.random() > 0.5:
            gamma = random.uniform(0.7, 1.5)
            if len(img.shape) == 3 and img.shape[0] == 1:
                img_2d = img[0]
            else:
                img_2d = img

            img_min = img_2d.min()
            img_max = img_2d.max()
            if img_max > img_min:
                img_norm = (img_2d - img_min) / (img_max - img_min)
                img_gamma = np.power(img_norm, gamma)
                img_2d = img_gamma * (img_max - img_min) + img_min

            sample['image'] = img_2d[np.newaxis, ...]
        return sample


class BrightnessTransform(object):
    def __call__(self, sample):
        img = sample['image']

        if random.random() > 0.5:
            factor = random.uniform(0.75, 1.25)
            if len(img.shape) == 3 and img.shape[0] == 1:
                img_2d = img[0]
            else:
                img_2d = img

            img_2d = img_2d * factor
            sample['image'] = img_2d[np.newaxis, ...]
        return sample


class GaussianNoiseTransform(object):
    def __init__(self, noise_variance=(0, 0.05)):
        self.noise_variance = noise_variance

    def __call__(self, sample):
        img = sample['image']

        if random.random() > 0.5:
            variance = random.uniform(self.noise_variance[0], self.noise_variance[1])
            if len(img.shape) == 3 and img.shape[0] == 1:
                img_2d = img[0]
            else:
                img_2d = img

            noise = np.random.normal(0, variance, img_2d.shape)
            img_2d = img_2d + noise
            sample['image'] = img_2d[np.newaxis, ...]
        return sample


class Normalize_tf(object):
    def __init__(self, mean=0.0, std=1.0):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        img = sample['image'].astype(np.float32)
        mask = sample['label'].astype(np.float32)

        if len(img.shape) == 3 and img.shape[0] == 1:
            img_2d = img[0]
        else:
            img_2d = img

        img_mean = img_2d.mean()
        img_std = img_2d.std()
        if img_std > 0:
            img_2d = (img_2d - img_mean) / img_std
        else:
            img_2d = img_2d - img_mean

        mask[mask > 0.5] = 1.0
        mask[mask <= 0.5] = 0.0

        sample['image'] = img_2d[np.newaxis, ...]
        sample['label'] = mask
        return sample


class ToTensor(object):
    def __call__(self, sample):
        img = sample['image'].astype(np.float32)
        mask = sample['label'].astype(np.float32)

        if len(img.shape) == 2:
            img = img[np.newaxis, ...]
        if len(mask.shape) == 2:
            mask = mask[np.newaxis, ...]

        img = torch.from_numpy(img).float()
        mask = torch.from_numpy(mask).float()

        sample['image'] = img
        sample['label'] = mask
        return sample


class Resize(object):
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, sample):
        img = sample['image']
        mask = sample['label']

        if len(img.shape) == 3 and img.shape[0] == 1:
            img_2d = img[0]
            mask_2d = mask[0] if mask.shape[0] == 1 else mask
        else:
            img_2d = img
            mask_2d = mask

        img_resized = cv2.resize(img_2d, self.size, interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask_2d.astype(np.float32), self.size, interpolation=cv2.INTER_NEAREST)

        sample['image'] = img_resized[np.newaxis, ...]
        sample['label'] = mask_resized[np.newaxis, ...]
        return sample
