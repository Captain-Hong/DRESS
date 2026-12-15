#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate sphere-projection image-mask pairs for offline training use.

Example:
    python preprocess_struct_aug.py --domains 1 2 3 4 --ball_curve 0.5
"""

import os
import argparse
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.anatomy_contrastive import CupCenteredSphereProjector


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess structure augmented images')
    parser.add_argument('--data_dir', type=str, 
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imagedata'),
                        help='fundus dataset root')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='output directory (default: <data_dir>/struct_aug)')
    parser.add_argument('--domains', nargs='+', type=int, default=[1, 2, 3, 4],
                        help='center IDs to process')
    parser.add_argument('--ball_curve', type=float, default=0.5,
                        help='sphere-projection curvature')
    parser.add_argument('--img_size', type=int, default=256,
                        help='output image size')
    parser.add_argument('--overwrite', action='store_true', default=False,
                        help='overwrite existing augmented files')
    return parser.parse_args()


def process_domain(domain_id, data_dir, output_dir, projector, args):
    """Generate augmented image-mask pairs for one center."""
    domain_name = f'Domain{domain_id}'
    
    for phase in ['train', 'test']:
        image_dir = os.path.join(data_dir, domain_name, phase, 'image')
        mask_dir = os.path.join(data_dir, domain_name, phase, 'mask')
        
        if not os.path.exists(image_dir):
            print(f'  [Skip] {domain_name}/{phase}: image dir not found')
            continue
        
        output_image_dir = os.path.join(output_dir, domain_name, phase, 'image')
        output_mask_dir = os.path.join(output_dir, domain_name, phase, 'mask')
        os.makedirs(output_image_dir, exist_ok=True)
        os.makedirs(output_mask_dir, exist_ok=True)
        
        image_files = glob(os.path.join(image_dir, '*.png'))
        
        if len(image_files) == 0:
            print(f'  [Skip] {domain_name}/{phase}: no images found')
            continue
        
        print(f'  Processing {domain_name}/{phase}: {len(image_files)} images')
        
        success_count = 0
        skip_count = 0
        error_count = 0
        
        for image_path in tqdm(image_files, desc=f'  {domain_name}/{phase}'):
            basename = os.path.basename(image_path)
            mask_path = os.path.join(mask_dir, basename.replace('.png', '_mask.png'))
            
            output_image_path = os.path.join(output_image_dir, basename)
            output_mask_path = os.path.join(output_mask_dir, basename.replace('.png', '_mask.png'))
            
            if not args.overwrite and os.path.exists(output_image_path) and os.path.exists(output_mask_path):
                skip_count += 1
                continue
            
            if not os.path.exists(mask_path):
                print(f'    [Warning] Mask not found: {mask_path}')
                error_count += 1
                continue
            
            try:
                image = Image.open(image_path).convert('RGB').resize((args.img_size, args.img_size), Image.LANCZOS)
                mask = Image.open(mask_path)
                if mask.mode == 'RGB':
                    mask = mask.convert('L')
                mask = mask.resize((args.img_size, args.img_size))
                
                struct_aug_image, struct_aug_label = projector.project_image(image, mask, return_label=True)
                
                struct_aug_image.save(output_image_path)
                Image.fromarray(struct_aug_label).save(output_mask_path)
                
                success_count += 1
                
            except Exception as e:
                print(f'    [Error] Failed to process {basename}: {e}')
                error_count += 1
        
        print(f'    Success: {success_count}, Skip: {skip_count}, Error: {error_count}')


def main():
    args = parse_args()
    
    if args.output_dir is None:
        args.output_dir = os.path.join(args.data_dir, 'struct_aug')
    
    print('=' * 60)
    print('Structure Augmentation Preprocessing')
    print('=' * 60)
    print(f'Data directory: {args.data_dir}')
    print(f'Output directory: {args.output_dir}')
    print(f'Domains: {args.domains}')
    print(f'Ball curve: {args.ball_curve}')
    print(f'Image size: {args.img_size}')
    print('=' * 60)
    
    projector = CupCenteredSphereProjector(
        ball_curve=args.ball_curve,
        img_size=args.img_size
    )
    
    for domain_id in args.domains:
        print(f'\nProcessing Domain {domain_id}...')
        process_domain(domain_id, args.data_dir, args.output_dir, projector, args)
    
    print('\n' + '=' * 60)
    print('Preprocessing completed!')
    print(f'Structure augmented images saved to: {args.output_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
