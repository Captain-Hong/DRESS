import torch
import numpy as np
from scipy.ndimage import morphology
from skimage.measure import label, regionprops
from scipy.ndimage import distance_transform_edt


def sample_minibatch_prostate(data, n_minibatch, n_sample):
    out = []
    for i in range(n_minibatch):
        idx = np.random.choice(data.size(0), n_sample, replace=False)
        out.append(data[idx])
    return torch.cat(out, dim=0)


def dice_coeff(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_coeff(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def hd95(pred, target, voxelspacing=None):
    """
    95th percentile Hausdorff Distance
    Aligned with Aegis/PROSTATE/metrics.py
    """
    pred = pred.cpu().numpy().squeeze()
    target = target.cpu().numpy().squeeze()

    if pred.sum() == 0 or target.sum() == 0:
        return torch.tensor(373.0)

    pred_border = pred - morphology.binary_erosion(pred)
    target_border = target - morphology.binary_erosion(target)

    if pred_border.sum() == 0 or target_border.sum() == 0:
        return torch.tensor(373.0)

    dt_pred = distance_transform_edt(1 - pred_border)
    dt_target = distance_transform_edt(1 - target_border)

    hd95_pred_to_target = np.percentile(dt_target[pred_border > 0], 95)
    hd95_target_to_pred = np.percentile(dt_pred[target_border > 0], 95)

    return torch.tensor(max(hd95_pred_to_target, hd95_target_to_pred))


def asd(pred, target, voxelspacing=None):
    """
    Average Surface Distance
    Aligned with Aegis/PROSTATE/metrics.py
    """
    pred = pred.cpu().numpy().squeeze()
    target = target.cpu().numpy().squeeze()

    if pred.sum() == 0 or target.sum() == 0:
        return torch.tensor(100.0)

    pred_border = pred - morphology.binary_erosion(pred)
    target_border = target - morphology.binary_erosion(target)

    if pred_border.sum() == 0 or target_border.sum() == 0:
        return torch.tensor(100.0)

    dt_target = distance_transform_edt(1 - target_border)
    dt_pred = distance_transform_edt(1 - pred_border)

    asd_pred_to_target = dt_target[pred_border > 0].mean()
    asd_target_to_pred = dt_pred[target_border > 0].mean()

    return torch.tensor((asd_pred_to_target + asd_target_to_pred) / 2.0)


def sensitivity(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)


def specificity(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    tn = ((1 - pred) * (1 - target)).sum()
    fp = (pred * (1 - target)).sum()
    return (tn + smooth) / (tn + fp + smooth)


def compute_metrics_3d(pred_volume, gt_volume):
    """
    Compute all metrics for a 3D volume
    Aligned with Aegis/PROSTATE/metrics.py
    """
    metrics = {}
    metrics['dice'] = dice_coeff(pred_volume, gt_volume).item()
    metrics['iou'] = iou_coeff(pred_volume, gt_volume).item()
    metrics['hd95'] = hd95(pred_volume, gt_volume).item()
    metrics['asd'] = asd(pred_volume, gt_volume).item()
    metrics['sensitivity'] = sensitivity(pred_volume, gt_volume).item()
    metrics['specificity'] = specificity(pred_volume, gt_volume).item()
    return metrics


# Numpy版本的指标函数
def dice_coeff_numpy(pred, target, smooth=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_coeff_numpy(pred, target, smooth=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def hausdorff_distance_95_numpy(pred, target, voxelspacing=None):
    """
    95th percentile Hausdorff Distance (numpy version)
    Aligned with Aegis/PROSTATE/metrics.py
    """
    pred = pred.squeeze()
    target = target.squeeze()

    if pred.sum() == 0 or target.sum() == 0:
        return 373.0

    pred_border = pred - morphology.binary_erosion(pred)
    target_border = target - morphology.binary_erosion(target)

    if pred_border.sum() == 0 or target_border.sum() == 0:
        return 373.0

    dt_pred = distance_transform_edt(1 - pred_border)
    dt_target = distance_transform_edt(1 - target_border)

    hd95_pred_to_target = np.percentile(dt_target[pred_border > 0], 95)
    hd95_target_to_pred = np.percentile(dt_pred[target_border > 0], 95)

    return max(hd95_pred_to_target, hd95_target_to_pred)


def average_surface_distance_numpy(pred, target, voxelspacing=None):
    """
    Average Surface Distance (numpy version)
    Aligned with Aegis/PROSTATE/metrics.py
    """
    pred = pred.squeeze()
    target = target.squeeze()

    if pred.sum() == 0 or target.sum() == 0:
        return 100.0

    pred_border = pred - morphology.binary_erosion(pred)
    target_border = target - morphology.binary_erosion(target)

    if pred_border.sum() == 0 or target_border.sum() == 0:
        return 100.0

    dt_target = distance_transform_edt(1 - target_border)
    dt_pred = distance_transform_edt(1 - pred_border)

    asd_pred_to_target = dt_target[pred_border > 0].mean()
    asd_target_to_pred = dt_pred[target_border > 0].mean()

    return (asd_pred_to_target + asd_target_to_pred) / 2.0


def sensitivity_numpy(pred, target, smooth=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)


def specificity_numpy(pred, target, smooth=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    tn = ((1 - pred) * (1 - target)).sum()
    fp = (pred * (1 - target)).sum()
    return (tn + smooth) / (tn + fp + smooth)
