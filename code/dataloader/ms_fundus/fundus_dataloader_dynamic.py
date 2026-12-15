#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fundus loader supporting clustering-based dynamic domain repartitioning."""

from __future__ import print_function, division
import os
import sys
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from glob import glob
import random
import copy
import torch


class FundusSegmentationDynamic(Dataset):
    """Fundus dataset with mutable pseudo-domain assignments.

    The loader can rebuild domain pools from clustering labels and return
    paired original and pre-generated structure-augmented samples.
    """

    def __init__(self,
                 base_dir=None,
                 phase='train',
                 splitid=[2, 3, 4],
                 transform=None,
                 state='train',
                 load_in_memory=True,
                 cluster_labels=None,
                 struct_aug_dir=None,
                 use_struct_aug=True,
                 ):
        """
        :param base_dir: path to fundus dataset directory
        :param phase: train/val/test
        :param splitid: Center IDs to load.
        :param transform: transform to apply
        :param load_in_memory: Whether to preload images into memory.
        :param cluster_labels: Mapping from sample index to pseudo-domain ID.
        :param struct_aug_dir: Directory containing pre-generated augmentations.
        :param use_struct_aug: Whether to return structure-augmented pairs.
        """
        self.state = state
        self.load_in_memory = load_in_memory
        self.phase = phase
        self.cluster_labels = cluster_labels
        self.use_struct_aug = use_struct_aug
        
        if base_dir is None:
            base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'imagedata')
        self._base_dir = base_dir.rstrip('/') + '/' if not base_dir.endswith('/') else base_dir
        
        if struct_aug_dir is None:
            struct_aug_dir = os.path.join(self._base_dir, 'struct_aug')
        self._struct_aug_dir = struct_aug_dir
        

        self.domain_to_site = {
            1: 'Domain1', 2: 'Domain2', 3: 'Domain3', 4: 'Domain4'
        }
        

        self.flags_DGS = ['gd', 'nd']
        self.flags_REF = ['g', 'n']
        self.flags_RIM = ['G', 'N', 'S']
        self.flags_REF_val = ['V']
        
        self.splitid = splitid
        SEED = 1212
        random.seed(SEED)
        

        self.all_images = []
        self.all_labels = []
        self.all_names = []
        self.all_original_domains = []
        self.all_domain_ids = []
        
        print(f'==> Loading {phase} data from domains: {splitid}')
        

        sample_idx = 0
        for id in splitid:
            image_dir = os.path.join(self._base_dir, f'Domain{id}', phase, 'image/')
            print(f'  Loading from: {image_dir}')
            
            imagelist = glob(image_dir + '*.png')
            mask_dir = os.path.join(self._base_dir, f'Domain{id}', phase, 'mask')
            
            for image_path in imagelist:
                basename = os.path.basename(image_path)
                gt_path = os.path.join(mask_dir, basename.replace('.png', '_mask.png'))
                
                if not os.path.exists(gt_path):
                    continue
                

                Flag = "NULL"
                if basename[0:2] in self.flags_DGS:
                    Flag = 'DGS'
                elif basename[0] in self.flags_REF:
                    Flag = 'REF'
                elif basename[0] in self.flags_RIM:
                    Flag = 'RIM'
                elif basename[0] in self.flags_REF_val:
                    Flag = 'REF_val'
                else:
                    print(f"[WARNING] Unknown dataset for file: {basename}")
                    continue
                

                self.all_images.append(image_path)
                self.all_labels.append(gt_path)
                self.all_names.append(basename)
                self.all_original_domains.append(Flag)
                self.all_domain_ids.append(id)
                sample_idx += 1
        
        print(f'  Total samples loaded: {len(self.all_images)}')
        

        self._build_domain_pools()
        
        self.transform = transform
        if self.load_in_memory:
            self._read_img_into_memory()
    
    def _build_domain_pools(self):
        """Build sampling pools from center labels or pseudo-domain labels."""
        if self.cluster_labels is None:

            print('  Using original domain split')
            unique_domains = list(set(self.all_original_domains))
            self.n_domains = len(unique_domains)
            self.domain_names = unique_domains
            

            self.image_pool = {name: [] for name in self.domain_names}
            self.label_pool = {name: [] for name in self.domain_names}
            self.img_name_pool = {name: [] for name in self.domain_names}
            self.idx_pool = {name: [] for name in self.domain_names}
            self.domain_id_pool = {name: [] for name in self.domain_names}
            
            for idx, (img, lbl, name, orig_domain, domain_id) in enumerate(zip(
                self.all_images, self.all_labels, self.all_names, self.all_original_domains, self.all_domain_ids)):
                self.image_pool[orig_domain].append(img)
                self.label_pool[orig_domain].append(lbl)
                self.img_name_pool[orig_domain].append(name)
                self.idx_pool[orig_domain].append(idx)
                self.domain_id_pool[orig_domain].append(domain_id)
        else:

            n_clusters = max(self.cluster_labels.values()) + 1
            print(f'  Using dynamic clustering split: {n_clusters} clusters')
            self.n_domains = n_clusters
            self.domain_names = [f'ClusterDomain{i}' for i in range(n_clusters)]
            

            self.image_pool = {name: [] for name in self.domain_names}
            self.label_pool = {name: [] for name in self.domain_names}
            self.img_name_pool = {name: [] for name in self.domain_names}
            self.idx_pool = {name: [] for name in self.domain_names}
            self.domain_id_pool = {name: [] for name in self.domain_names}
            
            for idx, (img, lbl, name, domain_id) in enumerate(zip(
                self.all_images, self.all_labels, self.all_names, self.all_domain_ids)):
                if idx in self.cluster_labels:
                    cluster_id = self.cluster_labels[idx]
                    domain_name = self.domain_names[cluster_id]
                    self.image_pool[domain_name].append(img)
                    self.label_pool[domain_name].append(lbl)
                    self.img_name_pool[domain_name].append(name)
                    self.idx_pool[domain_name].append(idx)
                    self.domain_id_pool[domain_name].append(domain_id)
        

        empty_keys = [key for key in list(self.image_pool.keys()) if len(self.image_pool[key]) < 1]
        for key in empty_keys:
            del self.image_pool[key]
            if key in self.label_pool:
                del self.label_pool[key]
            if key in self.img_name_pool:
                del self.img_name_pool[key]
            if key in self.idx_pool:
                del self.idx_pool[key]
            if key in self.domain_id_pool:
                del self.domain_id_pool[key]
        
        self.n_domains = len(self.image_pool)
        print(f'  Final number of domains: {self.n_domains}')
        for key in self.image_pool.keys():
            print(f'    {key}: {len(self.image_pool[key])} samples')
            if key not in self.idx_pool:
                print(f'      WARNING: {key} not in idx_pool!')
                self.idx_pool[key] = list(range(len(self.image_pool[key])))
            if key not in self.domain_id_pool:
                self.domain_id_pool[key] = [1] * len(self.image_pool[key])
    
    def set_cluster_labels(self, cluster_labels):
        """Update pseudo-domain labels and rebuild the sampling pools."""
        self.cluster_labels = cluster_labels
        self._build_domain_pools()

        if self.load_in_memory:
            self._read_img_into_memory()
    
    def __len__(self):
        max_len = 0
        for key in self.image_pool:
            if len(self.image_pool[key]) > max_len:
                max_len = len(self.image_pool[key])
        return max_len if max_len > 0 else 1
    
    def _load_one_item(self, image_path, label_path):
        """Load one sample and resize every center consistently."""
        _img = Image.open(image_path).convert('RGB').resize((256, 256), Image.LANCZOS)
        _target = Image.open(label_path)

        if _target.mode == 'RGB':
            _target = _target.convert('L')
        if self.state != 'prediction':
            _target = _target.resize((256, 256))

        return _img, _target
    
    def _load_struct_aug_item(self, domain_id, basename):
        """Load a pre-generated structure-augmented image-mask pair.
        Args:
            domain_id: Center ID (1, 2, 3, or 4).
            basename: Image filename.
        Returns:
            The augmented image and label as PIL images, or ``(None, None)``.
        """
        struct_aug_img_path = os.path.join(self._struct_aug_dir, f'Domain{domain_id}', self.phase, 'image', basename)
        struct_aug_label_path = os.path.join(self._struct_aug_dir, f'Domain{domain_id}', self.phase, 'mask', basename.replace('.png', '_mask.png'))
        
        if os.path.exists(struct_aug_img_path) and os.path.exists(struct_aug_label_path):
            struct_aug_img = Image.open(struct_aug_img_path).convert('RGB').resize((256, 256), Image.LANCZOS)
            struct_aug_label = Image.open(struct_aug_label_path)
            if struct_aug_label.mode == 'RGB':
                struct_aug_label = struct_aug_label.convert('L')
            if self.state != 'prediction':
                struct_aug_label = struct_aug_label.resize((256, 256))
            return struct_aug_img, struct_aug_label
        else:
            return None, None
    
    def __getitem__(self, index):
        if self.phase != 'test':
            sample = []
            for domain_code, key in enumerate(self.image_pool.keys()):
                if len(self.image_pool[key]) > 0:
                    idx = int(np.random.choice(len(self.image_pool[key]), 1)[0])
                    _img = self.image_pool[key][idx]
                    _target = self.label_pool[key][idx]
                    _img_name = self.img_name_pool[key][idx]

                    if key in self.idx_pool and idx < len(self.idx_pool[key]):
                        sample_idx = int(self.idx_pool[key][idx])
                    else:
                        sample_idx = idx

                    if key in self.domain_id_pool and idx < len(self.domain_id_pool[key]):
                        domain_id = self.domain_id_pool[key][idx]
                    else:
                        domain_id = 1
                    
                    if not self.load_in_memory:
                        _img, _target = self._load_one_item(_img, _target)
                    

                    anco_sample = {
                        'image': _img, 
                        'label': _target, 
                        'img_name': _img_name, 
                        'dc': domain_code,
                        'index': sample_idx,
                        'domain_id': domain_id,
                        'is_struct_aug': False,
                        'pair_id': sample_idx
                    }
                    
                    if self.transform is not None:
                        anco_sample = self.transform(anco_sample)
                    sample.append(anco_sample)
                    

                    if self.use_struct_aug:
                        struct_aug_img, struct_aug_label = self._load_struct_aug_item(domain_id, _img_name)
                        if struct_aug_img is not None:
                            aug_sample = {
                                'image': struct_aug_img,
                                'label': struct_aug_label,
                                'img_name': _img_name,
                                'dc': domain_code,
                                'index': sample_idx,
                                'domain_id': domain_id,
                                'is_struct_aug': True,
                                'pair_id': sample_idx
                            }
                            if self.transform is not None:
                                aug_sample = self.transform(aug_sample)
                            sample.append(aug_sample)
        else:
            sample = []
            for domain_code, key in enumerate(self.image_pool.keys()):
                try:
                    _img = self.image_pool[key][index]
                    _target = self.label_pool[key][index]
                    _img_name = self.img_name_pool[key][index]

                    if key in self.idx_pool and index < len(self.idx_pool[key]):
                        sample_idx = int(self.idx_pool[key][index])
                    else:
                        sample_idx = index

                    if key in self.domain_id_pool and index < len(self.domain_id_pool[key]):
                        domain_id = self.domain_id_pool[key][index]
                    else:
                        domain_id = 1
                    
                    if not self.load_in_memory:
                        _img, _target = self._load_one_item(_img, _target)
                    

                    anco_sample = {
                        'image': _img, 
                        'label': _target, 
                        'img_name': _img_name, 
                        'dc': domain_code,
                        'index': sample_idx,
                        'domain_id': domain_id,
                        'is_struct_aug': False,
                        'pair_id': sample_idx
                    }
                except (IndexError, KeyError):
                    continue
                if self.transform is not None:
                    anco_sample = self.transform(anco_sample)
                sample.append(anco_sample)
        return sample
    
    def _read_img_into_memory(self):
        """Preload all images and apply the same resize operation to every center."""
        for domain_name in self.image_pool.keys():
            for idx in range(len(self.image_pool[domain_name])):
                image_path = self.image_pool[domain_name][idx]
                label_path = self.label_pool[domain_name][idx]

                _img = Image.open(image_path).convert('RGB').resize((256, 256), Image.LANCZOS)
                _target = Image.open(label_path)

                if _target.mode == 'RGB':
                    _target = _target.convert('L')
                if self.state != 'prediction':
                    _target = _target.resize((256, 256))

                self.image_pool[domain_name][idx] = _img
                self.label_pool[domain_name][idx] = _target
    
    def __str__(self):
        return f'FundusDynamic(phase={self.phase}, n_domains={self.n_domains}, splitid={self.splitid})'
