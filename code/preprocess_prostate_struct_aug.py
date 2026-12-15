#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前列腺结构增强图预处理脚本
离线生成所有中心的结构增强图，保存到磁盘供训练使用

核心逻辑（与对比dataloader.py中的ProstateSphereProjector完全一致）：
- 以前列腺mask质心为中心
- 全部像素一起向中心压缩，距离中心越远压缩越多
- 压缩公式：compression_factor = 1 - ball_curve * (dist_normalized ** 2)

使用方法：
    python preprocess_struct_aug_prostate.py --centers BMC HK I2CVB RUNMC UCL --ball_curve 0.5
"""

import os
import argparse
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.anatomy_contrastive_prostate import ProstateCenteredProjector


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess prostate structure augmented images')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Processed_data_nii'),
                        help='数据目录')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认为data_dir下的struct_aug文件夹）')
    parser.add_argument('--centers', nargs='+', type=str,
                        default=['BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL'],
                        help='要处理的中心名称列表')
    parser.add_argument('--ball_curve', type=float, default=0.5,
                        help='球面弯曲强度（0-1），越大弯曲越强')
    parser.add_argument('--img_size', type=int, default=384,
                        help='图像尺寸')
    parser.add_argument('--overwrite', action='store_true', default=False,
                        help='是否覆盖已存在的文件')
    return parser.parse_args()


def find_matching_segmentation(img_path):
    """查找匹配的分割文件"""
    img_dir = os.path.dirname(img_path)
    img_name = os.path.basename(img_path)
    case_name = img_name.replace('.nii.gz', '').replace('.nii', '')

    possible_seg_names = [
        f"{case_name}_segmentation.nii.gz",
        f"{case_name}_segmentation.nii",
        f"{case_name}_Segmentation.nii.gz",
        f"{case_name}_Segmentation.nii",
    ]

    for seg_name in possible_seg_names:
        seg_path = os.path.join(img_dir, seg_name)
        if os.path.exists(seg_path):
            return seg_path
    return None


def preprocess_slice(x):
    """预处理切片（与dataloader中的_preprocess_slice完全一致）"""
    mask = x > 0
    if mask.sum() == 0:
        return np.expand_dims(x, axis=0)

    y = x[mask]
    lower = np.percentile(y, 0.2)
    upper = np.percentile(y, 99.8)

    x[mask & (x < lower)] = lower
    x[mask & (x > upper)] = upper

    return np.expand_dims(x, axis=0)


def process_center(center_name, data_dir, output_dir, projector, args):
    """处理单个中心的所有3D卷"""
    center_dir = os.path.join(data_dir, center_name)

    if not os.path.exists(center_dir):
        print(f'  [Skip] {center_name}: directory not found')
        return

    files = os.listdir(center_dir)

    case_files = {}
    for f in files:
        if not (f.endswith('.nii.gz') or f.endswith('.nii')):
            continue
        if 'segmentation' in f.lower():
            continue

        case_name = f.replace('.nii.gz', '').replace('.nii', '')
        if case_name not in case_files:
            case_files[case_name] = f
        elif f.endswith('.nii.gz'):
            case_files[case_name] = f

    if len(case_files) == 0:
        print(f'  [Skip] {center_name}: no volumes found')
        return

    print(f'  Processing {center_name}: {len(case_files)} volumes')

    success_count = 0
    skip_count = 0
    error_count = 0

    for case_name in tqdm(sorted(case_files.keys()), desc=f'  {center_name}'):
        img_file = case_files[case_name]
        img_path = os.path.join(center_dir, img_file)

        seg_path = find_matching_segmentation(img_path)
        if seg_path is None:
            print(f'    [Warning] Segmentation not found for {img_file}')
            error_count += 1
            continue

        try:
            img_sitk = sitk.ReadImage(img_path)
            label_sitk = sitk.ReadImage(seg_path)

            img_npy = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
            label_npy = sitk.GetArrayFromImage(label_sitk).astype(np.float32)

            for slice_idx in range(img_npy.shape[0]):
                if label_npy[slice_idx, :, :].max() <= 0:
                    continue

                slice_name = f"{case_name}_slice{slice_idx}"

                output_image_dir = os.path.join(output_dir, center_name, 'train', 'image')
                output_mask_dir = os.path.join(output_dir, center_name, 'train', 'mask')
                os.makedirs(output_image_dir, exist_ok=True)
                os.makedirs(output_mask_dir, exist_ok=True)

                output_image_path = os.path.join(output_image_dir, slice_name + '.npy')
                output_mask_path = os.path.join(output_mask_dir, slice_name + '.npy')

                if not args.overwrite and os.path.exists(output_image_path) and os.path.exists(output_mask_path):
                    skip_count += 1
                    continue

                img_slice = preprocess_slice(img_npy[slice_idx].copy())
                label_slice = label_npy[slice_idx].copy()
                label_slice[label_slice > 1] = 1

                img_slice_2d = img_slice[0]
                label_slice_2d = label_slice

                proj_image, proj_label = projector.project_image(
                    img_slice_2d, label_slice_2d, return_label=True
                )

                if isinstance(proj_image, np.ndarray):
                    np.save(output_image_path, proj_image)
                else:
                    np.save(output_image_path, np.array(proj_image))

                np.save(output_mask_path, proj_label)

                success_count += 1

        except Exception as e:
            print(f'    [Error] Failed to process {img_file}: {e}')
            error_count += 1

    print(f'    Success: {success_count}, Skip: {skip_count}, Error: {error_count}')


def main():
    args = parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(args.data_dir, 'struct_aug')

    print('=' * 60)
    print('Prostate Structure Augmentation Preprocessing')
    print('=' * 60)
    print(f'Data directory: {args.data_dir}')
    print(f'Output directory: {args.output_dir}')
    print(f'Centers: {args.centers}')
    print(f'Ball curve: {args.ball_curve}')
    print(f'Image size: {args.img_size}')
    print('=' * 60)

    projector = ProstateCenteredProjector(
        ball_curve=args.ball_curve,
        img_size=args.img_size
    )

    for center_name in args.centers:
        print(f'\nProcessing {center_name}...')
        process_center(center_name, args.data_dir, args.output_dir, projector, args)

    print('\n' + '=' * 60)
    print('Preprocessing completed!')
    print(f'Structure augmented images saved to: {args.output_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
