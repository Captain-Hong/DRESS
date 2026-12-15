import os.path as osp
import numpy as np
import os
import traceback
import cv2
import random
from skimage import morphology
import scipy
from PIL import Image
from skimage.measure import label, regionprops
from skimage.transform import rotate, resize
from skimage import measure, draw
import torch
from skimage.morphology import disk, erosion, dilation, opening, closing, white_tophat

import matplotlib.pyplot as plt
plt.switch_backend('agg')

def get_largest_fillhole(binary):
    label_image = label(binary)
    regions = regionprops(label_image)
    area_list = []
    for region in regions:
        area_list.append(region.area)
    if area_list:
        idx_max = np.argmax(area_list)
        binary[label_image != idx_max + 1] = 0
    return scipy.ndimage.binary_fill_holes(np.asarray(binary).astype(int))
def postprocessing(prediction, threshold=0.5, dataset='G'):
    """
    Apply thresholding and enforce the nested OC-inside-OD constraint.
    """
    import scipy.ndimage
    

    prediction = torch.sigmoid(prediction).data.cpu().numpy()
    disc_mask = (prediction[1] > 0.8).astype(np.uint8)
    cup_mask = (prediction[0] > 0.5).astype(np.uint8)
    

    cup_mask = cup_mask & disc_mask
    
    prediction_copy = np.copy(prediction)
    prediction_copy[0] = cup_mask
    prediction_copy[1] = disc_mask
    
    return prediction_copy


def joint_val_image(image, prediction, mask):
    ratio = 0.5
    _pred_cup = np.zeros([mask.shape[-2], mask.shape[-1], 3])
    _pred_disc = np.zeros([mask.shape[-2], mask.shape[-1], 3])
    _mask = np.zeros([mask.shape[-2], mask.shape[-1], 3])
    image = np.transpose(image, (1, 2, 0))

    _pred_cup[:, :, 0] = prediction[0]
    _pred_cup[:, :, 1] = prediction[0]
    _pred_cup[:, :, 2] = prediction[0]
    _pred_disc[:, :, 0] = prediction[1]
    _pred_disc[:, :, 1] = prediction[1]
    _pred_disc[:, :, 2] = prediction[1]
    _mask[:,:,0] = mask[0]
    _mask[:,:,1] = mask[1]

    pred_cup = np.add(ratio * image, (1 - ratio) * _pred_cup)
    pred_disc = np.add(ratio * image, (1 - ratio) * _pred_disc)
    mask_img = np.add(ratio * image, (1 - ratio) * _mask)

    joint_img = np.concatenate([image, mask_img, pred_cup, pred_disc], axis=1)
    return joint_img


def save_val_img(path, epoch, img):
    name = osp.join(path, "visualization", "epoch_%d.png" % epoch)
    out = osp.join(path, "visualization")
    if not osp.exists(out):
        os.makedirs(out)
    img_shape = img[0].shape
    stack_image = np.zeros([len(img) * img_shape[0], img_shape[1], img_shape[2]])
    for i in range(len(img)):
        stack_image[i * img_shape[0] : (i + 1) * img_shape[0], :, : ] = img[i]
    imsave(name, stack_image)


def save_per_img(patch_image, data_save_path, img_name, prob_map, gt=None, mask_path=None, ext="png"):
    if isinstance(prob_map, torch.Tensor):
        prob_map = prob_map.cpu().numpy()

    """
    Save contours over the restored fundus image. Ground truth is red,
    predicted OC is blue, and predicted OD is green.
    """
    try:

        if isinstance(patch_image, torch.Tensor):
            patch_image = patch_image.cpu().numpy()
        if isinstance(prob_map, torch.Tensor):
            prob_map = prob_map.cpu().numpy()
        if gt is not None and isinstance(gt, torch.Tensor):
            gt = gt.cpu().numpy()


        vis_dir = os.path.join(data_save_path, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)
        save_path = os.path.join(vis_dir, img_name.split('.')[0] + f'.{ext}')


        img_copy = patch_image.copy()




        if img_copy.min() < 0 and img_copy.max() <= 1.0 + 1e-6:
            img_copy = img_copy * 0.5 + 0.5



        if img_copy.ndim == 3 and img_copy.shape[0] in [1, 3]:
            img_copy = img_copy.transpose(1, 2, 0)


        if img_copy.ndim == 2:
            img_copy = np.stack([img_copy] * 3, axis=-1)
        elif img_copy.shape[-1] == 1:
            img_copy = np.repeat(img_copy, 3, axis=-1)



        if img_copy.dtype != np.uint8:
            if img_copy.max() <= 1.0 + 1e-6 and img_copy.min() >= -1e-6:
                img_copy = (img_copy * 255).astype(np.uint8)
            elif img_copy.max() > 1.0 and img_copy.min() >= 0:
                img_copy = img_copy.astype(np.uint8)
            else:
                print(
                    f"Warning: img_copy has unexpected range [{img_copy.min()}, {img_copy.max()}] for uint8 conversion. Clipping to [0,255].")
                img_copy = np.clip(img_copy, 0, 255).astype(np.uint8)


        if img_copy.ndim == 3 and img_copy.shape[-1] == 3:
            vis_image = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
        else:
            vis_image = img_copy


        vis_image = np.ascontiguousarray(vis_image)


        contour_thickness = 1

        oc_pred = prob_map[0]

        if oc_pred.ndim == 3 and oc_pred.shape[0] == 1:
            oc_pred = oc_pred.squeeze(0)
        oc_contours = measure.find_contours(oc_pred, 0.5)
        for cnt in oc_contours:

            cnt = np.flip(cnt, axis=1).astype(np.int32).reshape(-1, 1, 2)
            cnt = np.ascontiguousarray(cnt)

            cv2.drawContours(vis_image, [cnt], -1, (255, 0, 0), contour_thickness)


        od_pred = prob_map[1]

        if od_pred.ndim == 3 and od_pred.shape[0] == 1:
            od_pred = od_pred.squeeze(0)
        od_contours = measure.find_contours(od_pred, 0.5)
        for cnt in od_contours:
            cnt = np.flip(cnt, axis=1).astype(np.int32).reshape(-1, 1, 2)
            cnt = np.ascontiguousarray(cnt)

            cv2.drawContours(vis_image, [cnt], -1, (0, 255, 0), contour_thickness)


        if gt is not None:

            gt_oc_data = gt[0]
            if gt_oc_data.ndim == 3 and gt_oc_data.shape[0] == 1:
                gt_oc_data = gt_oc_data.squeeze(0)
            gt_oc_contours = measure.find_contours(gt_oc_data, 0.5)
            for cnt in gt_oc_contours:
                cnt = np.flip(cnt, axis=1).astype(np.int32).reshape(-1, 1, 2)
                cnt = np.ascontiguousarray(cnt)

                cv2.drawContours(vis_image, [cnt], -1, (0, 0, 255), contour_thickness)

            gt_od_data = gt[1]
            if gt_od_data.ndim == 3 and gt_od_data.shape[0] == 1:
                gt_od_data = gt_od_data.squeeze(0)
            gt_od_contours = measure.find_contours(gt_od_data, 0.5)
            for cnt in gt_od_contours:
                cnt = np.flip(cnt, axis=1).astype(np.int32).reshape(-1, 1, 2)
                cnt = np.ascontiguousarray(cnt)

                cv2.drawContours(vis_image, [cnt], -1, (0, 0, 255), contour_thickness)


        cv2.imwrite(save_path, vis_image)
        print(f"Successfully saved: {save_path}")
        return save_path

    except Exception as e:
        print(f"Error in save_per_img: {e}")
        traceback.print_exc()
        return None


def sample_minibatch_fundus(stl_image, n_parts, n_samples):
    '''
    Create a batch with 'n_parts' number of 2D images where n_parts is number of 2D slices.
    input param:
         stl_image: input batch of 2D style codes
         n_parts: number of slices per 
         n_samples: number of sample times
    return:
         fin_batch: swapped batch of 2D images.
    '''

    #select indexes of 'm' slices out of total M.
    fin_batch=[]
    for step in range(n_samples):
        im_ns=random.sample(range(0, stl_image.size(0)), n_parts)
        for vol_index in im_ns:
            #if n_parts=4, then for each volume: create 4 partitions, pick 4 samples overall (1 from each partition randomly)
            fin_batch.append(stl_image[vol_index])

    return torch.stack(fin_batch, dim=0)
