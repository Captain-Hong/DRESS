#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Test CDDSA for multi-site prostate MRI segmentation
Adapted from test_cddsa.py (fundus) following Aegis OPTIC→PROSTATE migration paradigm

Key changes from fundus version:
  - Data: PIL→SimpleITK, PNG→NII, 3ch→1ch, 256→384
  - Model: in_channel 3→1, num_classes 2→1, img_size 256→384
  - Domains: 4 fundus domains → 6 prostate centers (BIDMC,BMC,HK,I2CVB,RUNMC,UCL)
  - Test: 2D slice → 3D volume reconstruction (aligned with Aegis/PROSTATE/test.py)
  - Metrics: Dice, IoU, HD95, ASD, Sensitivity, Specificity
  - Reference: Aegis/PROSTATE/test.py, Aegis/PROSTATE/metrics.py
"""
import argparse
import logging
import os
import sys
import yaml
import tqdm
import random
import torch
import numpy as np
import gc
from datetime import datetime
from torchvision import transforms
from dataloader.prostate.prostate_dataloader import ProstateSegmentation, PROSTATE_CENTERS
from dataloader.prostate import prostate_transforms as tr
from models.networks.sdnet_prostate import MEncoder, AEncoder, Segmentor, Ada_Decoder
from utils.average_meter import AverageMeter
from utils.utils_prostate import (compute_metrics_3d, dice_coeff, iou_coeff, hd95, asd, sensitivity, specificity,
                                    dice_coeff_numpy, iou_coeff_numpy, hausdorff_distance_95_numpy,
                                    average_surface_distance_numpy, sensitivity_numpy, specificity_numpy)


def parse_args():
    desc = "Pytorch implementation of CDDSA for Prostate MRI (RanGu)"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
    parser.add_argument('--seed', type=int, default=123, help='random seed')
    parser.add_argument('--exp_dir', type=str, default='./exp/ms_prostate/test_cddsa')
    parser.add_argument('--data_dir', type=str, default='./Processed_data_nii')
    parser.add_argument('--data_size', type=int, default=384)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--resume', default=None, help='checkpoint path')
    parser.add_argument('--datasetTest', nargs='+', type=str,
                        default=['BIDMC'],
                        help='test centers from: BIDMC,BMC,HK,I2CVB,RUNMC,UCL')
    parser.add_argument('--in_channel', type=int, default=1)
    parser.add_argument('--z_length', type=int, default=16)
    parser.add_argument('--anatomy_channel', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--weight_init', type=str, default="xavier")
    parser.add_argument('--cpu', action='store_true', help='Use CPU for testing')

    return parser.parse_args()


def test_3d_volume_streaming(model, dataloader, args):
    """
    3D volume reconstruction test with streaming processing to save memory.
    Processes one volume at a time, computes metrics, then frees memory.
    """
    m_encoder = model['M_enc']
    a_encoder = model['A_enc']
    segmentor = model['Seg']
    decoder = model['Dec']

    m_encoder.eval()
    a_encoder.eval()
    segmentor.eval()
    decoder.eval()

    # 先收集所有样本信息，但不存储数据
    all_samples = []
    for num, sample in enumerate(dataloader):
        case_name = sample['case_name'][0]
        # slice_idx 可能是 int 或 tensor
        if torch.is_tensor(sample['slice_idx']):
            slice_idx = sample['slice_idx'].item()
        elif isinstance(sample['slice_idx'], (list, tuple)):
            slice_idx = sample['slice_idx'][0].item() if torch.is_tensor(sample['slice_idx'][0]) else sample['slice_idx'][0]
        else:
            slice_idx = sample['slice_idx']
        all_samples.append({
            'idx': num,
            'case_name': case_name,
            'slice_idx': slice_idx
        })

    # 按case分组
    case_slices = {}
    for s in all_samples:
        case_name = s['case_name']
        if case_name not in case_slices:
            case_slices[case_name] = []
        case_slices[case_name].append(s)

    logging.info(f"\n===== Processing {len(case_slices)} volumes =====")

    # 指标收集
    all_metrics = {
        'dice': [], 'iou': [], 'hd95': [], 'asd': [],
        'sensitivity': [], 'specificity': []
    }

    # 逐个case处理
    for case_idx, (case_name, slices) in enumerate(sorted(case_slices.items())):
        logging.info(f"Processing case {case_idx+1}/{len(case_slices)}: {case_name} ({len(slices)} slices)")

        # 按slice_idx排序
        slices_sorted = sorted(slices, key=lambda x: x['slice_idx'])

        pred_slices = []
        gt_slices = []

        # 处理这个case的所有slices
        for s in tqdm.tqdm(slices_sorted, desc=f'Case {case_name}', ncols=80, leave=False):
            # 获取对应样本 (dataloader本身就是Dataset)
            sample = dataloader[s['idx']]

            if args.cpu:
                img_val = sample['image'].unsqueeze(0)
                gt_val = sample['label'].unsqueeze(0)
            else:
                img_val = sample['image'].unsqueeze(0).cuda()
                gt_val = sample['label'].unsqueeze(0).cuda()

            with torch.no_grad():
                a_out = a_encoder(img_val)
                pred_val = segmentor(a_out)

            pred_val = torch.sigmoid(pred_val)
            pred_binary = (pred_val > 0.5).float()

            # 转为numpy并立即释放GPU内存
            pred_np = pred_binary[0, 0].cpu().numpy().astype(np.uint8)
            gt_np = gt_val[0, 0].cpu().numpy().astype(np.uint8)

            pred_slices.append(pred_np)
            gt_slices.append(gt_np)

            del pred_val, pred_binary, a_out, img_val, gt_val
            if not args.cpu:
                torch.cuda.empty_cache()

        # 重建3D体积
        pred_volume = np.stack(pred_slices, axis=0)
        gt_volume = np.stack(gt_slices, axis=0)

        # 计算指标
        dice = dice_coeff_numpy(pred_volume, gt_volume)
        iou = iou_coeff_numpy(pred_volume, gt_volume)

        try:
            hd = hausdorff_distance_95_numpy(pred_volume, gt_volume)
        except:
            hd = np.nan
        try:
            asd_val = average_surface_distance_numpy(pred_volume, gt_volume)
        except:
            asd_val = np.nan
        sens = sensitivity_numpy(pred_volume, gt_volume)
        spec = specificity_numpy(pred_volume, gt_volume)

        logging.info(f"  Dice={dice:.4f}, IoU={iou:.4f}, HD95={hd:.2f}, ASD={asd_val:.2f}")

        all_metrics['dice'].append(dice)
        all_metrics['iou'].append(iou)
        all_metrics['hd95'].append(hd)
        all_metrics['asd'].append(asd_val)
        all_metrics['sensitivity'].append(sens)
        all_metrics['specificity'].append(spec)

        # 立即释放内存
        del pred_volume, gt_volume, pred_slices, gt_slices
        gc.collect()

    # 打印总结
    logging.info("\n========== Test Results (Per Volume Average) ==========")
    for metric_name in all_metrics:
        values = [v for v in all_metrics[metric_name] if not np.isnan(v)]
        if len(values) > 0:
            mean_val = np.mean(values)
            std_val = np.std(values)
            logging.info('  %s: %.4f ± %.4f' % (metric_name, mean_val, std_val))
        else:
            logging.info('  %s: No valid values' % metric_name)

    # 保存结果
    result_dir = os.path.join(args.workspace, 'test_results')
    os.makedirs(result_dir, exist_ok=True)

    with open(os.path.join(result_dir, 'metrics.txt'), 'w') as f:
        f.write("===== Per Volume Results =====\n")
        case_names = sorted(case_slices.keys())
        for i, case_name in enumerate(case_names):
            f.write(f"\nCase {case_name}:\n")
            for metric_name in all_metrics:
                val = all_metrics[metric_name][i]
                f.write(f"  {metric_name}: {val:.4f}\n")

        f.write("\n===== Summary =====\n")
        for metric_name in all_metrics:
            values = [v for v in all_metrics[metric_name] if not np.isnan(v)]
            if len(values) > 0:
                mean_val = np.mean(values)
                std_val = np.std(values)
                f.write('%s: %.4f ± %.4f\n' % (metric_name, mean_val, std_val))

    return all_metrics


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if args.deterministic:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if not args.cpu:
            torch.cuda.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True

    now = datetime.now()
    test_str = '_'.join(args.datasetTest)
    args.workspace = os.path.join(args.exp_dir, 'test_' + test_str, now.strftime('%Y%m%d_%H%M%S.%f'))
    if not os.path.exists(args.workspace):
        os.makedirs(args.workspace)
    logging.basicConfig(filename=os.path.join(args.workspace, 'test.log'), level=logging.INFO,
                        format='%(asctime)s %(message)s')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

    for name, v in vars(args).items():
        logging.info(name + ': ' + str(v))
    with open(os.path.join(args.workspace, 'config.yaml'), 'w') as f:
        yaml.safe_dump(args.__dict__, f, default_flow_style=False)

    composed_transforms_ts = transforms.Compose([
        tr.CenterCrop(args.data_size),
        tr.Normalize_tf(),
        tr.ToTensor()
    ])

    test_set = ProstateSegmentation(base_dir=args.data_dir, splitid=args.datasetTest,
                                    transform=composed_transforms_ts, target_size=args.data_size, phase='test')
    # 注意：这里不用DataLoader，直接用dataset索引访问

    m_encoder = MEncoder(z_length=args.z_length, in_channel=args.in_channel, img_size=args.data_size)
    a_encoder = AEncoder(in_channel=args.in_channel, width=args.data_size, height=args.data_size, ndf=16,
                         num_output_channels=args.anatomy_channel, norm='batchnorm', upsample='bilinear')
    segmentor = Segmentor(num_output_channels=args.anatomy_channel, num_class=args.num_classes)
    decoder = Ada_Decoder(anatomy_out_channel=args.anatomy_channel, z_length=args.z_length, out_channel=args.in_channel)

    if args.cpu:
        device = 'cpu'
        models = {'M_enc': m_encoder, 'A_enc': a_encoder, 'Seg': segmentor, 'Dec': decoder}
    else:
        device = 'cuda'
        models = {'M_enc': m_encoder.cuda(), 'A_enc': a_encoder.cuda(), 'Seg': segmentor.cuda(), 'Dec': decoder.cuda()}

    if args.resume:
        if args.cpu:
            checkpoint = torch.load(args.resume, map_location='cpu')
        else:
            checkpoint = torch.load(args.resume)
        for keys, md in models.items():
            pretrained_dict = checkpoint[keys]
            model_dict = md.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            md.load_state_dict(model_dict)
            models[keys] = md
        logging.info('Loaded checkpoint from: %s' % args.resume)
    else:
        logging.error('No checkpoint provided! Use --resume to specify model path.')
        sys.exit(1)

    # 使用流式处理
    test_3d_volume_streaming(models, test_set, args)


if __name__ == '__main__':
    main()
