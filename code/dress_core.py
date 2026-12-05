#!/usr/bin/python3
# -*- coding: utf-8 -*-
import os
os.environ['OPENBLAS_NUM_THREADS'] = '64'
os.environ['OMP_NUM_THREADS'] = '64'

import argparse
import logging
import os
import sys
import yaml
import math
import tqdm
import random
import torch
import timeit
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

from utils.losses import *
from datetime import datetime
from torchvision import transforms
from torchvision.utils import make_grid
from dataloader.ms_fundus.fundus_dataloader_dynamic import FundusSegmentationDynamic
from dataloader.ms_fundus import fundus_transforms as tr
from torch.utils.data import DataLoader
from models.networks.sdnet import MEncoder, AEncoder, Segmentor, Ada_Decoder
from utils.average_meter import AverageMeter
from utils.utils_fundus import sample_minibatch_fundus
from tensorboardX import SummaryWriter
from pytorch_metric_learning import losses

torch.set_default_tensor_type('torch.FloatTensor')


class ClusteringHistory:
    """Track clustering history for visualization and comparison."""
    def __init__(self):
        self.history = []
        self.sample_labels_history = []
        self.epoch0_original_domain_dist = None
        
    def add_clustering(self, epoch, n_clusters, cluster_labels_dict, method_name, total_samples=None, original_domains=None):
        """Record one clustering result.
        
        Args:
            epoch: Current epoch index.
            n_clusters: Number of clusters.
            cluster_labels_dict: Mapping from sample index to cluster label.
            method_name: Name of the clustering method.
            total_samples: Fixed dataset size; inferred from labels when omitted.
            original_domains: Original center labels used only for visualization.
        """

        domain_counts = {}
        for label in cluster_labels_dict.values():
            domain_counts[label] = domain_counts.get(label, 0) + 1
        

        if total_samples is None:
            total_samples = len(cluster_labels_dict)
        
        record = {
            'epoch': epoch,
            'n_clusters': n_clusters,
            'method': method_name,
            'total_samples': total_samples,
            'domain_counts': domain_counts,
            'domain_distribution': {k: v/total_samples for k, v in domain_counts.items()}
        }
        

        if epoch == 0 and original_domains is not None:
            self.epoch0_original_domain_dist = self._compute_original_domain_distribution(
                cluster_labels_dict, original_domains
            )
            record['original_domain_dist'] = self.epoch0_original_domain_dist
        elif epoch == 0 and self.epoch0_original_domain_dist is not None:
            record['original_domain_dist'] = self.epoch0_original_domain_dist
            
        self.history.append(record)
        


        max_sample_id = max(cluster_labels_dict.keys())
        labels_array = np.zeros(max_sample_id + 1, dtype=np.int32) - 1
        for sample_id, label in cluster_labels_dict.items():
            labels_array[sample_id] = label
        self.sample_labels_history.append({
            'epoch': epoch,
            'labels': labels_array,
            'n_clusters': n_clusters
        })
        
        return record
    
    def _compute_original_domain_distribution(self, cluster_labels_dict, original_domains):
        """Compute the original-center distribution inside each pseudo-domain.
        
        Args:
            cluster_labels_dict: Mapping from sample index to pseudo-domain label.
            original_domains: Original center label for every sample.
            
        Returns:
            A nested mapping of pseudo-domain ID, center name, and sample count.
        """

        unique_original_domains = sorted(list(set(original_domains)))
        

        new_domain_ids = sorted(list(set(cluster_labels_dict.values())))
        

        distribution = {}
        for new_id in new_domain_ids:
            distribution[new_id] = {orig: 0 for orig in unique_original_domains}
        

        for sample_idx, new_domain_id in cluster_labels_dict.items():
            if sample_idx < len(original_domains):
                orig_domain = original_domains[sample_idx]
                if new_domain_id in distribution:
                    distribution[new_domain_id][orig_domain] += 1
        
        return distribution
    
    def print_table(self):
        """Print the clustering history table."""
        logging.info("\n" + "="*80)
        logging.info("Clustering History Summary")
        logging.info("="*80)
        logging.info(f"{'Epoch':<10} {'Method':<25} {'#Domains':<12} {'Total Samples':<15} {'Domain Distribution'}")
        logging.info("-"*80)
        
        for record in self.history:
            epoch = record['epoch']
            method = record['method']
            n_clusters = record['n_clusters']
            total = record['total_samples']
            
            dist_str = ", ".join([f"D{k}:{v}" for k, v in sorted(record['domain_counts'].items())])
            
            logging.info(f"{epoch:<10} {method:<25} {n_clusters:<12} {total:<15} {dist_str}")
        
        logging.info("="*80)
    
    def save_visualization(self, output_dir):
        """Save clustering-history visualizations."""
        import matplotlib.pyplot as plt
        
        if len(self.history) == 0:
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        epochs = [r['epoch'] for r in self.history]
        n_clusters_list = [r['n_clusters'] for r in self.history]
        methods = [r['method'] for r in self.history]
        
        all_domains = set()
        for r in self.history:
            all_domains.update(r['domain_counts'].keys())
        all_domains = sorted(all_domains)
        

        fig1, ax1 = plt.subplots(figsize=(10, 6))
        colors = ['red' if 'VGG16' in m else 'blue' for m in methods]
        ax1.scatter(epochs, n_clusters_list, c=colors, s=100, alpha=0.7)
        ax1.plot(epochs, n_clusters_list, 'k--', alpha=0.3)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Number of Domains')
        ax1.set_title('Domain Count Evolution')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(2, 9)
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='VGG16+PCA16 (External)'),
            Patch(facecolor='blue', alpha=0.7, label='Style Encoder (Dynamic)')
        ]
        ax1.legend(handles=legend_elements, loc='best')
        
        save_path1 = os.path.join(output_dir, '01_domain_count_evolution.png')
        plt.tight_layout()
        plt.savefig(save_path1, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Saved: {save_path1}")
        

        fig2, ax2 = plt.subplots(figsize=(12, 6))
        x_pos = range(len(self.history))
        bottom = [0] * len(self.history)
        
        colors_dist = plt.cm.tab10(np.linspace(0, 1, len(all_domains)))
        
        for i, domain_id in enumerate(all_domains):
            counts = [r['domain_counts'].get(domain_id, 0) for r in self.history]
            ax2.bar(x_pos, counts, bottom=bottom, label=f'Domain {domain_id}', 
                   color=colors_dist[i % len(colors_dist)], alpha=0.8)
            bottom = [b + c for b, c in zip(bottom, counts)]
        
        ax2.set_xlabel('Clustering Event')
        ax2.set_ylabel('Sample Count')
        ax2.set_title('Sample Distribution Across Domains')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([f"E{r['epoch']}" for r in self.history], rotation=45)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        save_path2 = os.path.join(output_dir, '02_sample_distribution.png')
        plt.tight_layout()
        plt.savefig(save_path2, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Saved: {save_path2}")
        

        epoch0_record = None
        for record in self.history:
            if record['epoch'] == 0:
                epoch0_record = record
                break
        
        if epoch0_record and 'original_domain_dist' in epoch0_record:
            orig_dist = epoch0_record['original_domain_dist']
            new_domain_ids = sorted(orig_dist.keys())
            

            all_original_domains = set()
            for dist in orig_dist.values():
                all_original_domains.update(dist.keys())
            all_original_domains = sorted(list(all_original_domains))
            
            fig3, ax3 = plt.subplots(figsize=(12, 7))
            x_pos = range(len(new_domain_ids))
            bottom = [0] * len(new_domain_ids)
            

            colors_orig = plt.cm.Set3(np.linspace(0, 1, len(all_original_domains)))
            
            for i, orig_domain in enumerate(all_original_domains):
                counts = [orig_dist[new_id].get(orig_domain, 0) for new_id in new_domain_ids]
                ax3.bar(x_pos, counts, bottom=bottom, label=f'Original {orig_domain}', 
                       color=colors_orig[i % len(colors_orig)], alpha=0.85, edgecolor='white', linewidth=0.5)
                bottom = [b + c for b, c in zip(bottom, counts)]
            
            ax3.set_xlabel('New Domain (After Clustering)', fontsize=12)
            ax3.set_ylabel('Sample Count', fontsize=12)
            ax3.set_title(f'Epoch 0: New Domains Composition by Original Domains\n({epoch0_record["method"]})', fontsize=14)
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels([f'Pseudo-Domain {new_id}' for new_id in new_domain_ids])
            ax3.legend(title='Original Domains', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax3.grid(True, alpha=0.3, axis='y')
            

            for i, new_id in enumerate(new_domain_ids):
                total = sum(orig_dist[new_id].values())
                ax3.text(i, total + 5, str(total), ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            save_path3 = os.path.join(output_dir, '03_epoch0_domain_composition.png')
            plt.tight_layout()
            plt.savefig(save_path3, dpi=300, bbox_inches='tight')
            plt.close()
            logging.info(f"Saved: {save_path3}")
        else:
            logging.info("Skipping Epoch 0 composition plot: original domain distribution not available")
        

        csv_path = os.path.join(output_dir, 'clustering_history.csv')
        with open(csv_path, 'w') as f:
            f.write("Epoch,Method,NumDomains,TotalSamples,DomainDistribution\n")
            for record in self.history:
                dist_str = ";".join([f"D{k}:{v}" for k, v in sorted(record['domain_counts'].items())])
                f.write(f"{record['epoch']},{record['method']},{record['n_clusters']},"
                       f"{record['total_samples']},\"{dist_str}\"\n")
        logging.info(f"Saved clustering history CSV to {csv_path}")



clustering_history = ClusteringHistory()


def parse_args():
    desc = "CDDSA with Dynamic Domain Re-clustering for Fundus"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
    parser.add_argument('--seed', type=int, default=123, help='random seed')
    
    # dir config
    parser.add_argument('--exp_dir', type=str, default='./exp/ms_fundus/train_vgg16_tsne')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imagedata'))
    
    # data config
    parser.add_argument('--data_size', type=int, default=256)
    
    # GPU config
    parser.add_argument('--gpu', type=str, default='0')
    
    # training config
    parser.add_argument('--resume', default=None, help='checkpoint path')
    parser.add_argument('--datasetTrain', nargs='+', type=int, default=[2, 3, 4],
                        help='train sites: 1,2,3,4')
    parser.add_argument('--datasetTest', nargs='+', type=int, default=[1],
                        help='test sites: 1,2,3,4')
    parser.add_argument('--in_channel', type=int, default=3)
    parser.add_argument('--z_length', type=int, default=16)
    parser.add_argument('--anatomy_channel', type=int, default=8)
    

    parser.add_argument('--enable_dynamic_clustering', action='store_true', default=True,
                        help='enable dynamic domain repartitioning')
    parser.add_argument('--min_clusters', type=int, default=3,
                        help='minimum candidate number of clusters')
    parser.add_argument('--max_clusters', type=int, default=8,
                        help='maximum candidate number of clusters')
    parser.add_argument('--clustering_quality_metric', type=str, default='silhouette',
                        choices=['silhouette', 'calinski_harabasz', 'davies_bouldin'])
    parser.add_argument('--recluster_interval', type=int, default=100,
                        help='number of epochs between dynamic domain repartitioning steps (default: 100)')

    

    parser.add_argument('--use_vgg16_pca_clustering', action='store_true', default=True,
                        help='initialize pseudo-domains with frozen VGG16 and PCA16 features')
    parser.add_argument('--vgg16_pca_dim', type=int, default=16,
                        help='PCA output dimension')
    parser.add_argument('--vgg16_max_points', type=int, default=3000,
                        help='maximum number of samples used for VGG16 feature extraction')
    parser.add_argument('--vgg16_output_dir', type=str, default='vgg16_pca16_results',
                        help='output directory for VGG16/PCA16 visualizations')
    

    parser.add_argument('--kl_w', type=float, default=0.001)
    parser.add_argument('--seg_w', type=float, default=1.0)
    parser.add_argument('--reco_w', type=float, default=1.0)
    parser.add_argument('--recoz_w', type=float, default=1.0)
    parser.add_argument('--style_w', type=float, default=0.1)
    parser.add_argument('--cont_w', type=float, default=0.2)
    

    parser.add_argument('--disable_struct_contrast', action='store_true', default=False,
                        help='disable structure contrastive learning')
    parser.add_argument('--struct_contrast_w', type=float, default=0.1,
                        help='weight of the structure contrastive loss')
    parser.add_argument('--struct_seg_w', type=float, default=0.25,
                        help='segmentation-loss weight for structure-augmented samples')
    parser.add_argument('--struct_aug_dir', type=str, default=None,
                        help='directory containing pre-generated structure augmentations')
    
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--n_minibatch', type=int, default=8)
    parser.add_argument('--n_sample', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--epoches', type=int, default=200)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('-wi', '--weight_init', type=str, default="xavier")
    parser.add_argument('--print_interval', type=int, default=1)
    parser.add_argument('--save_interval', type=int, default=25)
    
    return parser.parse_args()


def find_optimal_clusters(features, min_clusters=2, max_clusters=8, metric='silhouette'):
    """Select the number of clusters using the configured quality metric."""
    if len(features) < min_clusters + 1:
        return min_clusters
    
    best_n_clusters = min_clusters
    best_score = -1
    

    max_clusters = min(max_clusters, len(features) - 1)
    
    for n_clusters in range(min_clusters, max_clusters + 1):
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(features)
            
            if metric == 'silhouette':
                score = silhouette_score(features, cluster_labels)
            else:
                score = silhouette_score(features, cluster_labels)
            
            if score > best_score:
                best_score = score
                best_n_clusters = n_clusters
                
        except Exception as e:
            logging.warning(f"Clustering failed for n_clusters={n_clusters}: {e}")
            continue
    
    logging.info(f"Optimal clusters: {best_n_clusters}, score: {best_score:.4f}")
    return best_n_clusters


def extract_style_features(model, dataset, device):
    """Extract style representations for all unique training samples."""
    m_encoder = model['M_enc']
    m_encoder.eval()
    

    style_features_dict = {}
    

    all_images = dataset.all_images
    total_samples = len(all_images)
    
    logging.info(f"Extracting style features from {total_samples} samples...")
    
    with torch.no_grad():
        for sample_idx in tqdm.tqdm(range(total_samples), desc='Extracting style features'):

            img_path = all_images[sample_idx]
  
            _img = Image.open(img_path).convert('RGB').resize((256, 256), Image.LANCZOS)

            from torchvision import transforms
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            image_tensor = transform(_img).unsqueeze(0).to(device)  # (1, 3, 256, 256)

            z_out, _, _ = m_encoder(image_tensor)
            
            style_features_dict[sample_idx] = z_out.cpu().numpy()

    sample_indices = np.array(list(style_features_dict.keys()), dtype=np.int32)
    style_features = np.concatenate(list(style_features_dict.values()), axis=0)
    
    logging.info(f"Extracted {len(sample_indices)} unique style features")
    
    return style_features, sample_indices


def perform_clustering(style_features, sample_indices, min_clusters, max_clusters, metric):
    """Cluster style features and return sample-to-cluster assignments."""
    optimal_n_clusters = find_optimal_clusters(
        style_features, min_clusters, max_clusters, metric
    )
    
    kmeans = KMeans(n_clusters=optimal_n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(style_features)
    
    cluster_dict = {int(idx): int(label) for idx, label in zip(sample_indices, cluster_labels)}
    
    logging.info(f"Clustering completed: {optimal_n_clusters} clusters from {len(style_features)} samples")
    
    for i in range(optimal_n_clusters):
        count = np.sum(cluster_labels == i)
        logging.info(f"  Cluster {i}: {count} samples")
    
    return cluster_dict, optimal_n_clusters


class VGG16FeatureExtractor(nn.Module):
    """Frozen VGG16 feature extractor used for domain initialization."""
    def __init__(self, backbone):
        super().__init__()
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(*list(backbone.classifier.children())[:6])

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def build_vgg16_extractor(device):
    """Build the ImageNet-pretrained VGG16 feature extractor."""
    try:
        from torchvision.models import VGG16_Weights, vgg16
    except Exception as exc:
        raise RuntimeError("torchvision is required for VGG16 feature extraction") from exc

    logging.info("Loading VGG16 weights...")
    weights = VGG16_Weights.IMAGENET1K_V1
    backbone = vgg16(weights=weights)
    model = VGG16FeatureExtractor(backbone).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def preprocess_for_vgg(images):
    """Resize and normalize model inputs for ImageNet-pretrained VGG16."""

    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    elif images.shape[1] > 3:
        images = images[:, :3, :, :]
    

    images = F.interpolate(images, size=(224, 224), mode='bilinear', align_corners=False)
    

    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    images = torch.clamp(images, 0.0, 1.0)
    images = (images - mean) / std
    return images


def extract_vgg16_features(dataset, device, max_points=3000):
    """Extract one VGG16 feature vector for each selected sample."""
    vgg_model = build_vgg16_extractor(device)

    features_dict = {}
    
    all_images = dataset.all_images
    all_original_domains = dataset.all_original_domains
    total_samples = len(all_images)
    
    logging.info(f"Extracting VGG16 features from {total_samples} samples (max {max_points} points)...")
    
    with torch.no_grad():
        for sample_idx in tqdm.tqdm(range(min(total_samples, max_points)), desc='Extracting VGG16 features'):
            if sample_idx >= max_points:
                break
            
            img_path = all_images[sample_idx]
            
            _img = Image.open(img_path).convert('RGB').resize((256, 256), Image.LANCZOS)
            
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            image_tensor = transform(_img).unsqueeze(0).to(device)  # (1, 3, 256, 256)
            
            images_vgg = preprocess_for_vgg(image_tensor)
            feat = vgg_model(images_vgg).detach().cpu().numpy()
            
            features_dict[sample_idx] = feat[0]
    
    if not features_dict:
        return np.zeros((0, 1), dtype=np.float32), np.array([])
    
    sample_indices = np.array(list(features_dict.keys()), dtype=np.int32)
    features = np.stack(list(features_dict.values()), axis=0)
    
    logging.info(f"Extracted {len(sample_indices)} unique VGG16 features")
    
    return features, sample_indices


def perform_pca16_clustering(features, sample_indices, min_clusters, max_clusters, metric, pca_dim=16, output_dir='pca16_results', seed=42):
    """Reduce VGG16 features with PCA and cluster the embeddings."""
    logging.info(f"Performing PCA16 clustering with pca_dim={pca_dim}")
    
    logging.info(f"Running PCA on {len(features)} points, reducing to {pca_dim} dimensions...")
    pca = PCA(n_components=pca_dim, random_state=seed)
    embeddings = pca.fit_transform(features)
    
    logging.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    
    optimal_n_clusters = find_optimal_clusters(embeddings, min_clusters, max_clusters, metric)
    
    kmeans = KMeans(n_clusters=optimal_n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)
    
    cluster_dict = {int(idx): int(label) for idx, label in zip(sample_indices, cluster_labels)}
    
    logging.info(f"PCA16 clustering completed: {optimal_n_clusters} clusters from {len(features)} samples")
    
    for i in range(optimal_n_clusters):
        count = np.sum(cluster_labels == i)
        logging.info(f"  Cluster {i}: {count} samples")
    
    os.makedirs(output_dir, exist_ok=True)
    save_pca_visualization(embeddings, cluster_labels, output_dir, seed)
    
    return cluster_dict, optimal_n_clusters, embeddings


def save_pca_visualization(embeddings, labels, output_dir, seed):
    """Plot the first two PCA dimensions and their cluster assignments."""
    try:
        plt.figure(figsize=(10, 8))
        unique_labels = sorted(set(labels))
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            plt.scatter(embeddings[mask, 0], embeddings[mask, 1], 
                       c=[colors[i]], s=20, alpha=0.6, label=f'Cluster {label}')
        
        plt.title(f'PCA Visualization of VGG16 Features (seed={seed})')
        plt.xlabel('PCA dimension 1')
        plt.ylabel('PCA dimension 2')
        plt.legend()
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'pca_vgg16_clusters_seed{seed}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Saved PCA visualization to {save_path}")
    except Exception as e:
        logging.warning(f"Failed to save PCA visualization: {e}")



def validate_slice(M_enc, A_enc, Seg, Dec, dataloader, args, writer, iter_num):
    """Evaluate optic-cup and optic-disc Dice on the held-out center."""
    training = M_enc.training
    M_enc.eval()
    A_enc.eval()
    Seg.eval()
    Dec.eval()

    val_dice = AverageMeter()
    with torch.no_grad():
        for num, sample in enumerate(tqdm.tqdm(dataloader, total=len(dataloader), ncols=80, leave=False)):
            for batch in sample:
                img_val, gt_val = batch['image'].cuda(), batch['label'].cuda()

                with torch.no_grad():
                    a_out = A_enc(img_val)
                    pred_val = Seg(a_out)
                    z_out, mu_out, logvar_out = M_enc(img_val)
                    # for reconstruction
                    reco = Dec(a_out, mu_out)

                pred_val = torch.sigmoid(pred_val)
                val_dice.update(val_dice_class(pred_val.permute(0, 2, 3, 1) > 0.75, gt_val.permute(0, 2, 3, 1),
                                               num_class=args.num_classes))

                if (num + 1) % (args.print_interval + 25) == 0:
                    # summarywriter image
                    grid_image = make_grid(img_val.clone().cpu().data, args.batch_size, normalize=True)
                    pred_show = pred_val.clone().cpu().data
                    gt_show = gt_val.clone().cpu().data
                    writer.add_image('val/images', grid_image, iter_num)
                    writer.add_images('val/cup_ground_truths', gt_show[:, 0:1, :, :], iter_num)
                    writer.add_images('val/cup_preds', pred_show[:, 0:1, :, :], iter_num)
                    writer.add_images('val/disc_ground_truths', gt_show[:, 1:2, :, :], iter_num)
                    writer.add_images('val/disc_preds', pred_show[:, 1:2, :, :], iter_num)

    if training:
        M_enc.train()
        A_enc.train()
        Seg.train()
        Dec.train()

    return val_dice.avg


def train(model, train_loader, writer, args, epoch, optimizer):
    """Train DRESS for one epoch.

    Original and structure-augmented views are separate batch entries.
    ``is_struct_aug`` identifies augmented entries, while ``pair_id`` links
    each augmented view to its original image.
    """
    m_encoder = model['M_enc']
    a_encoder = model['A_enc']
    segmentor = model['Seg']
    decoder = model['Dec']
    
    device = next(model['M_enc'].parameters()).device
    
    def to_scalar(x):
        return x.detach().item() if torch.is_tensor(x) else float(x)
    
    l1_distance = torch.nn.L1Loss()
    dice_criterion = DiceLoss()
    bce_criterion = torch.nn.BCELoss()
    style_criterion = losses.NTXentLoss(temperature=0.1).to(device)
    

    n_domains = len(train_loader.dataset.domain_names)
    domain_loss = []
    for i in range(n_domains):
        domain_loss.append({
            'kl': AverageMeter(),
            'seg': AverageMeter(),
            'reco': AverageMeter(),
            'recoz': AverageMeter(),
            'total': AverageMeter()
        })
    style_loss_epoch = AverageMeter()
    cont_loss_epoch = AverageMeter()
    struct_contrast_loss_epoch = AverageMeter()
    struct_seg_loss_epoch = AverageMeter()
    

    for batch_idx, sample in tqdm.tqdm(
            enumerate(train_loader), total=len(train_loader),
            desc=f'Train epoch={epoch}', ncols=80, leave=False):
        
        domain_stylec = [[] for _ in range(n_domains)]
        domain_content = [[] for _ in range(n_domains)]
        

        original_features = {}  # {pair_id: a_out}
        struct_aug_features = {}  # {pair_id: a_out}
        original_domain_codes = {}  # {pair_id: domain_code}
        
        a_encoder.train()
        segmentor.train()
        m_encoder.train()
        decoder.train()
        
        total_loss = 0
        
        for domain in sample:
            image = domain['image'].to(device)
            label = domain['label'].to(device)
            dc = domain['dc']  
            if isinstance(dc, torch.Tensor):
                dc = dc.item() if dc.numel() == 1 else int(dc[0])
            is_struct_aug = domain.get('is_struct_aug', False)
            if isinstance(is_struct_aug, torch.Tensor):
                is_struct_aug = is_struct_aug.item() if is_struct_aug.numel() == 1 else bool(is_struct_aug.all())
            pair_id = domain.get('pair_id', dc)
            if isinstance(pair_id, torch.Tensor):
                pair_id = pair_id.item() if pair_id.numel() == 1 else int(pair_id[0])
            

            a_out = a_encoder(image)
            seg_pred = segmentor(a_out)
            z_out, mu_out, logvar_out = m_encoder(image)
            

            reco = decoder(a_out, z_out)
            z_out_tiled, _, _ = m_encoder(reco)
            
            seg_pred = torch.sigmoid(seg_pred)
            

            domain_stylec[dc].append(z_out)
            domain_content[dc].append(a_out)
            


            unique_pair_id = (dc, pair_id)
            if is_struct_aug:
                struct_aug_features[unique_pair_id] = a_out.detach()
            else:
                original_features[unique_pair_id] = a_out
                original_domain_codes[unique_pair_id] = dc
            

            dice_loss_cup = dice_criterion(
                seg_pred[:, 0:1].permute(0, 2, 3, 1),
                label[:, 0:1].permute(0, 2, 3, 1),
                num_class=1
            )
            dice_loss_disc = dice_criterion(
                seg_pred[:, 1:2].permute(0, 2, 3, 1),
                label[:, 1:2].permute(0, 2, 3, 1),
                num_class=1
            )
            dice_loss = 0.75 * dice_loss_cup + 0.25 * dice_loss_disc
            bce_loss = bce_criterion(seg_pred, label)
            seg_loss = 0.5 * (dice_loss + bce_loss)
            

            if not is_struct_aug:
                reco_loss = l1_distance(reco, image)
                kl_loss = KL_divergence(logvar_out, mu_out)
                recoz_loss = l1_distance(z_out_tiled, z_out)
                
                domain_total_loss = (args.kl_w * kl_loss +
                                    args.seg_w * seg_loss +
                                    args.reco_w * reco_loss +
                                    args.recoz_w * recoz_loss)
                

                domain_loss[dc]['kl'].update(kl_loss.cpu())
                domain_loss[dc]['reco'].update(reco_loss.cpu())
                domain_loss[dc]['recoz'].update(recoz_loss.cpu())
            else:

                seg_loss = seg_loss * args.struct_seg_w
                struct_seg_loss_epoch.update(seg_loss.cpu())
                domain_total_loss = seg_loss
            
            total_loss += domain_total_loss
            domain_loss[dc]['seg'].update(seg_loss.cpu())
            domain_loss[dc]['total'].update(domain_total_loss.cpu())
        


        all_domains_have_data = all(len(domain_stylec[i]) > 0 for i in range(n_domains))
        if all_domains_have_data:
            minibatch_domain_stylec = [[] for _ in range(n_domains)]
            domain_label = [[] for _ in range(n_domains)]
            
            reco_zout = 0
            for i in range(n_domains):
                domain_stacked_stylec = torch.cat(domain_stylec[i], dim=0)
                reco_zout += domain_stacked_stylec * (1 - torch.rand(
                    domain_stacked_stylec.size(0), 1).to(device) * 2)
                
                domain_label[i] = torch.tensor([i] * args.n_minibatch, device=device)
                minibatch_domain_stylec[i] = sample_minibatch_fundus(
                    domain_stacked_stylec, args.n_minibatch, 1)
            
            embeddings = torch.cat(minibatch_domain_stylec, dim=0)
            labels = torch.cat(domain_label, dim=0)
            style_loss = style_criterion(embeddings, labels)
            total_loss += args.style_w * style_loss
            style_loss_epoch.update(style_loss.cpu())
            

            domain_content_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            for i in range(n_domains):
                domain_stacked_aout = torch.cat(domain_content[i], dim=0)
                new_reco = decoder(domain_stacked_aout, reco_zout)
                new_aout = a_encoder(new_reco)
                domain_content_loss += l1_distance(new_aout, domain_stacked_aout)
            
            total_loss += args.cont_w * (domain_content_loss / n_domains)
            cont_loss_epoch.update(domain_content_loss.cpu())
        



        if not args.disable_struct_contrast and len(original_features) > 0 and len(struct_aug_features) > 0:

            common_pair_ids = set(original_features.keys()) & set(struct_aug_features.keys())
            
            if len(common_pair_ids) > 0:

                orig_embeddings = []
                style_aug_embeddings = []
                struct_aug_embeddings = []
                
                for pair_id in common_pair_ids:
                    orig_feat = original_features[pair_id]
                    struct_aug_feat = struct_aug_features[pair_id]
                    

                    # orig_feat shape: [batch, channel, H, W]

                    random_factor = 1 - torch.rand(orig_feat.size(0), 1, 1, 1, device=device) * 2  # [-1, 1]
                    style_aug_feat = orig_feat * random_factor
                    
                    orig_embeddings.append(orig_feat)
                    style_aug_embeddings.append(style_aug_feat)
                    struct_aug_embeddings.append(struct_aug_feat)
                
                if len(orig_embeddings) > 1:

                    orig_embeddings = torch.cat(orig_embeddings, dim=0)
                    style_aug_embeddings = torch.cat(style_aug_embeddings, dim=0)
                    struct_aug_embeddings = torch.cat(struct_aug_embeddings, dim=0)
                    
                    batch_size = orig_embeddings.size(0)
                    orig_flat = orig_embeddings.reshape(batch_size, -1)
                    style_aug_flat = style_aug_embeddings.reshape(batch_size, -1)
                    struct_aug_flat = struct_aug_embeddings.reshape(batch_size, -1)
                    

                    orig_flat = F.normalize(orig_flat, p=2, dim=1)
                    style_aug_flat = F.normalize(style_aug_flat, p=2, dim=1)
                    struct_aug_flat = F.normalize(struct_aug_flat, p=2, dim=1)
                    

                    all_embeddings = torch.cat([orig_flat, style_aug_flat, struct_aug_flat], dim=0)
                    



                    all_labels = torch.cat([
                        torch.arange(batch_size, device=device),
                        torch.arange(batch_size, device=device),
                        torch.arange(batch_size, 2*batch_size, device=device)
                    ], dim=0)
                    

                    struct_contrast_loss = style_criterion(all_embeddings, all_labels)
                    
                    total_loss += args.struct_contrast_w * struct_contrast_loss
                    struct_contrast_loss_epoch.update(struct_contrast_loss.cpu())
        

        total_loss = total_loss / n_domains
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    logging.info(f'\n Epoch[{epoch+1}/{args.epoches}] - LR: {optimizer.param_groups[0]["lr"]:.6f}')
    for i in range(n_domains):
        logging.info(f'\t Domain-{i}: [Total: {to_scalar(domain_loss[i]["total"].avg):.4f}] '
                    f'KL={to_scalar(domain_loss[i]["kl"].avg):.4f}, '
                    f'Seg={to_scalar(domain_loss[i]["seg"].avg):.4f}, '
                    f'Reco={to_scalar(domain_loss[i]["reco"].avg):.4f}')
    logging.info(f'\t All: Style={to_scalar(style_loss_epoch.avg):.4f}, '
                f'Content={to_scalar(cont_loss_epoch.avg):.4f}, '
                f'Struct_Contrast={to_scalar(struct_contrast_loss_epoch.avg):.4f}, '
                f'Struct_Seg={to_scalar(struct_seg_loss_epoch.avg):.4f}')
    avg_total_loss = sum(to_scalar(domain_loss[i]['total'].avg) for i in range(n_domains)) / n_domains
    return avg_total_loss


def main():
    args = parse_args()
    if args.recluster_interval <= 0:
        raise ValueError('--recluster_interval must be a positive integer')
    if args.struct_aug_dir is None:
        args.struct_aug_dir = os.path.join(args.data_dir, 'struct_aug')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.deterministic:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
    

    now = datetime.now()
    args.workspace = os.path.join(
        args.exp_dir,
        f'train{str(args.datasetTrain)}_test{str(args.datasetTest)}',
        now.strftime('%Y%m%d_%H%M%S')
    )
    os.makedirs(args.workspace, exist_ok=True)
    
    logging.basicConfig(
        filename=os.path.join(args.workspace, 'train.log'),
        level=logging.INFO,
        format='%(asctime)s %(message)s'
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    
    logging.info(f'Using device: {args.device}')
    logging.info(f'Enable dynamic clustering: {args.enable_dynamic_clustering}')
    

    args.best_val_dice, args.best_epoch = torch.tensor([0.0, 0.0]), 1
    

    with open(os.path.join(args.workspace, 'config.yaml'), 'w') as f:
        yaml.dump(vars(args), f)
    

    transform_list = [
        tr.RandomScaleCrop(256),
        tr.RandomRotate(20),
        tr.RandomFlip(),
        tr.elastic_transform(),
        tr.adjust_light(),
        tr.Normalize_tf(),
        tr.ToTensor()
    ]
    
    composed_transforms_tr = transforms.Compose(transform_list)
    

    composed_transforms_test = transforms.Compose([
        tr.Normalize_tf(),
        tr.ToTensor()
    ])
    

    logging.info('\n=== Step 1: Loading all training data ===')
    initial_dataset = FundusSegmentationDynamic(
        base_dir=args.data_dir,
        phase='train',
        splitid=args.datasetTrain,
        transform=composed_transforms_tr,
        cluster_labels=None,
        struct_aug_dir=args.struct_aug_dir,
        use_struct_aug=not args.disable_struct_contrast
    )
    

    total_train_samples = len(initial_dataset.all_images)
    logging.info(f'Total training samples: {total_train_samples}')
    

    initial_loader = DataLoader(
        initial_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    

    test_dataset = FundusSegmentationDynamic(
        base_dir=args.data_dir,
        phase='test',
        splitid=args.datasetTest,
        transform=composed_transforms_test,
        cluster_labels=None,
        struct_aug_dir=args.struct_aug_dir,
        use_struct_aug=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    logging.info(f'Test samples: {len(test_dataset)}')
    

    logging.info('\n=== Step 2: Initializing model ===')
    m_encoder = MEncoder(z_length=args.z_length, in_channel=args.in_channel, img_size=args.data_size)
    a_encoder = AEncoder(in_channel=args.in_channel, width=256, height=256, ndf=16,
                         num_output_channels=args.anatomy_channel, norm='batchnorm', upsample='bilinear')
    segmentor = Segmentor(num_output_channels=args.anatomy_channel, num_class=2)
    decoder = Ada_Decoder(anatomy_out_channel=args.anatomy_channel, z_length=args.z_length, out_channel=args.in_channel)
    
    models = {
        'M_enc': m_encoder.to(args.device),
        'A_enc': a_encoder.to(args.device),
        'Seg': segmentor.to(args.device),
        'Dec': decoder.to(args.device)
    }
    

    logging.info(f'Using VGG16+PCA16 pseudo-domain initialization with periodic re-clustering')
    
    if args.resume:
        checkpoint = torch.load(args.resume)
        for key, model in models.items():
            model.load_state_dict(checkpoint[key])
    

    optimizer = optim.Adam([
        {'params': m_encoder.parameters()},
        {'params': a_encoder.parameters()},
        {'params': segmentor.parameters()},
        {'params': decoder.parameters()}
    ], betas=(0.9, 0.99), lr=args.learning_rate)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.9, patience=8, min_lr=1e-4
    )
    

    writer = SummaryWriter(log_dir=os.path.join(args.workspace, 'tensorboard'))
    

    cluster_labels = None
    if args.enable_dynamic_clustering:
        logging.info('\n=== Step 3: Performing initial clustering (OUTSIDE CDDSA framework) ===')
        

        if args.use_vgg16_pca_clustering:
            logging.info('Using VGG16 + PCA16 for initial domain clustering (framework-external)...')
            pca_output_dir = os.path.join(args.workspace, args.vgg16_output_dir)
            

            vgg_features, sample_indices = extract_vgg16_features(
                initial_dataset, args.device, max_points=args.vgg16_max_points
            )
            

            cluster_labels, n_clusters, _ = perform_pca16_clustering(
                vgg_features, sample_indices,
                args.min_clusters, args.max_clusters,
                args.clustering_quality_metric,
                pca_dim=args.vgg16_pca_dim,
                output_dir=pca_output_dir,
                seed=args.seed
            )
            logging.info(f'VGG16+PCA16 initial clustering: {n_clusters} clusters (framework-external)')
            logging.info(f'These clusters will be used as "pseudo-artificial domains" for warmup')


            clustering_history.add_clustering(
                epoch=0,
                n_clusters=n_clusters,
                cluster_labels_dict=cluster_labels,
                method_name='VGG16+PCA16 (External)',
                total_samples=total_train_samples,
                original_domains=initial_dataset.all_original_domains
            )
            clustering_history.print_table()
        else:


            style_features, sample_indices = extract_style_features(models, initial_dataset, args.device)
            cluster_labels, n_clusters = perform_clustering(
                style_features, sample_indices,
                args.min_clusters, args.max_clusters,
                args.clustering_quality_metric
            )
            logging.info(f'Initial clustering: {n_clusters} clusters')


    logging.info('\n=== Step 4: Creating dataset with dynamic domain split ===')
    train_dataset = FundusSegmentationDynamic(
        base_dir=args.data_dir,
        phase='train',
        splitid=args.datasetTrain,
        transform=composed_transforms_tr,
        cluster_labels=cluster_labels,
        struct_aug_dir=args.struct_aug_dir,
        use_struct_aug=not args.disable_struct_contrast
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )
    
    logging.info(f'Final training domains: {train_dataset.n_domains}')
    

    logging.info('\n=== Step 5: Starting training ===')
    logging.info('Using VGG16+PCA16 pseudo-domains for training')
    logging.info(f'Re-clustering every {args.recluster_interval} epochs using style encoder features')

    best_train_loss = float('inf')
    best_epoch = 1

    for epoch in range(args.start_epoch, args.epoches):
        if epoch > 0 and epoch % args.recluster_interval == 0:
            logging.info(f'\n=== Re-clustering at epoch {epoch} (every {args.recluster_interval} epochs) ===')
            logging.info('Switching to style encoder features for re-clustering...')
            logging.info(f'Using fixed clustering range: {args.min_clusters} ~ {args.max_clusters}')

            style_features, sample_indices = extract_style_features(models, train_dataset, args.device)
            cluster_labels, n_clusters = perform_clustering(
                style_features, sample_indices,
                args.min_clusters, args.max_clusters,
                args.clustering_quality_metric
            )
            train_dataset.set_cluster_labels(cluster_labels)
            logging.info(f'Re-clustering completed: {n_clusters} clusters')
            writer.add_scalar('Clustering/n_clusters', n_clusters, epoch)


            clustering_history.add_clustering(
                epoch=epoch,
                n_clusters=n_clusters,
                cluster_labels_dict=cluster_labels,
                method_name='Style Encoder (Dynamic)',
                total_samples=total_train_samples
            )
            clustering_history.print_table()


        train_loss = train(models, train_loader, writer, args, epoch, optimizer)
        

        iteration = epoch * len(train_loader)
        m_encoder = models['M_enc']
        a_encoder = models['A_enc']
        segmentor = models['Seg']
        decoder = models['Dec']
        val_dice = validate_slice(m_encoder, a_encoder, segmentor, decoder, test_loader, args, writer, iteration)
        cup_dice, disc_dice = val_dice[0].item(), val_dice[1].item()
        avg_dice = (cup_dice + disc_dice) / 2
        logging.info(f'Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Cup Dice={cup_dice:.4f}, Val Disc Dice={disc_dice:.4f}, Val Avg Dice={avg_dice:.4f}')
        writer.add_scalar('Val/cup_dice', cup_dice, epoch)
        writer.add_scalar('Val/disc_dice', disc_dice, epoch)
        writer.add_scalar('Val/avg_dice', avg_dice, epoch)


        model_dir = os.path.join(args.workspace, 'models')
        os.makedirs(model_dir, exist_ok=True)
        if torch.mean(val_dice) >= torch.mean(args.best_val_dice):
            logging.info('\n Epoch[%4d/%4d] --> Dice improved from %.4f (cup=%.4f, disc=%.4f in epoch %4d) to %.4f (cup=%.4f, disc=%.4f)' %
                     (epoch + 1, args.epoches, torch.mean(args.best_val_dice), args.best_val_dice[0], args.best_val_dice[1], args.best_epoch,
                     torch.mean(val_dice),
                     val_dice[0], val_dice[1]))
            args.best_val_dice, args.best_epoch = val_dice, epoch + 1
            best_model_path = os.path.join(model_dir, 'best_model.pth')
            torch.save({k: v.state_dict() for k, v in models.items() if k in ['M_enc', 'A_enc', 'Seg', 'Dec']}, 
                       best_model_path)
        else:
            logging.info('\n Epoch[%4d/%4d] --> Dice did not improved with %.4f (cup=%.4f, disc=%.4f in epoch %d)' %
                         (epoch + 1, args.epoches, torch.mean(args.best_val_dice), args.best_val_dice[0], args.best_val_dice[1],
                          args.best_epoch))


        scheduler.step(torch.mean(val_dice))


        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(model_dir, f'checkpoint_epoch_{epoch+1:04d}.pth')
            torch.save({k: v.state_dict() for k, v in models.items() if k in ['M_enc', 'A_enc', 'Seg', 'Dec']}, 
                       checkpoint_path)
            logging.info(f'  Checkpoint saved to {checkpoint_path}')
    
    writer.close()
    

    logging.info('\n' + '='*80)
    logging.info('Generating Clustering Visualization...')
    clustering_history.save_visualization(args.workspace)
    clustering_history.print_table()
    logging.info('='*80)
    
    logging.info(f'Training completed. Total epochs: {args.epoches}, Best epoch: {args.best_epoch}, Best Val Dice: cup={args.best_val_dice[0]:.4f}, disc={args.best_val_dice[1]:.4f}')


if __name__ == '__main__':
    main()
