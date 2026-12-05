#!/usr/bin/env python
import os
import cv2
import sys
import pytz
import tqdm
import torch
import random
import argparse
import numpy as np
import os.path as osp
import torch.nn.functional as F

from torchvision import transforms
from torch.autograd import Variable
from torch.utils.data import DataLoader
from dataloader import utils
from dataloader.ms_fundus.fundus_dataloader import FundusSegmentation
from dataloader.ms_fundus import fundus_transforms as tr
# from scipy.misc import imsave
from utils.utils_fundus import joint_val_image, postprocessing, save_per_img
from utils.losses import *
from datetime import datetime
import traceback
import json
from models.networks.sdnet import AEncoder, Segmentor
from medpy.metric import binary

torch.set_default_tensor_type('torch.FloatTensor')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
    parser.add_argument('--seed', type=int, default=123, help='random seed')
    # dir config
    parser.add_argument('--exp_dir', type=str, default='./exp/ms_fundus/train_cddsa')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'imagedata'))
    # data config
    parser.add_argument('--data_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='auto',
                        help='device to use: auto, cpu, cuda, or cuda:N')
    # test config
    parser.add_argument('--model-file', type=str, required=True,
                        help='path to a DRESS checkpoint containing A_enc and Seg')
    parser.add_argument('--datasetTest', nargs='+', type=int, default=[1], choices=[1, 2, 3, 4],
                        help='held-out fundus center ID')
    parser.add_argument('--dataset', type=str, default='test', help='test folder id contain images ROIs to test')
    parser.add_argument('--in_channel', type=int, default=3)
    parser.add_argument('--output-dir', type=str, default=None,
                        help='result directory (default: outputs/test_center_<ID>)')
    parser.add_argument('--save-imgs', action='store_true',
                        help='save prediction visualizations')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--z_length', type=int, default=16)
    parser.add_argument('--anatomy_channel', type=int, default=8)
    parser.add_argument('--eval_scale', type=int, default=800,
                        help='pixel scale used to report ASD/HD95; use 0 for the native input scale')
    args = parser.parse_args()

    if args.deterministic:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)  # Numpy module.
        random.seed(args.seed)  # Python random module.
        torch.manual_seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA device requested but CUDA is unavailable: {args.device}')

    model_file = args.model_file
    if not os.path.isfile(model_file):
        raise FileNotFoundError(f'Checkpoint not found: {model_file}')
    output_path = args.output_dir or os.path.join('outputs', f'test_center_{args.datasetTest[0]}')
    os.makedirs(output_path, exist_ok=True)
    if args.save_imgs:
        img_save_root = os.path.join(output_path, 'test_results')
        print('==> Save images: ON. Visualization and debug maps will be saved under:\n    %s' % os.path.abspath(
            img_save_root))

    # 1. dataset
    composed_transforms_test = transforms.Compose([
        tr.Normalize_tf(),
        tr.ToTensor()
    ])
    db_test = FundusSegmentation(base_dir=args.data_dir, phase='test', splitid=args.datasetTest,
                                 transform=composed_transforms_test, state='prediction')
    batch_size = args.batch_size
    test_loader = DataLoader(db_test, batch_size=batch_size, shuffle=False, num_workers=1, pin_memory=True)

    # 2. deployment model: segmentation uses only the anatomy encoder and segmentor
    a_encoder = AEncoder(in_channel=args.in_channel, width=256, height=256, ndf=16,
                         num_output_channels=args.anatomy_channel, norm='batchnorm', upsample='bilinear')
    segmentor = Segmentor(num_output_channels=args.anatomy_channel, num_class=args.num_classes)
    models = {'A_enc': a_encoder.to(device), 'Seg': segmentor.to(device)}

    print('==> Loading model file: %s' % (model_file))
    checkpoint = torch.load(model_file, map_location=device, weights_only=False)
    for keys, md in models.items():
        if keys not in checkpoint:
            raise KeyError(f'Checkpoint is missing required module: {keys}')
        pretrained_dict = checkpoint[keys]
        md.load_state_dict(pretrained_dict, strict=True)
        models[keys] = md

    val_cup_dice = []
    val_disc_dice = []
    total_hd_OC = []
    total_hd_OD = []
    total_asd_OC = []
    total_asd_OD = []
    timestamp_start = datetime.now(pytz.timezone('Asia/Hong_Kong'))
    total_num = 0

    models['A_enc'].eval()
    models['Seg'].eval()
    for batch_idx, (sample) in tqdm.tqdm(enumerate(test_loader), total=len(test_loader), ncols=80, leave=False):
        for batch in sample:
            data = batch['image']
            target = batch['label']
            img_name = batch['img_name']
            data, target = data.to(device), target.to(device)
            data, target = Variable(data), Variable(target)

            with torch.no_grad():
                a_out = models['A_enc'](data)
                prediction = models['Seg'](a_out)

            prediction = torch.nn.functional.interpolate(prediction, size=(target.size()[2], target.size()[3]),
                                                         mode="bilinear")
            data = torch.nn.functional.interpolate(data, size=(target.size()[2], target.size()[3]), mode="bilinear")

            target_numpy = target.data.cpu()
            imgs = data.data.cpu()
            hd_OC = 100
            asd_OC = 100
            hd_OD = 100
            asd_OD = 100
            for i in range(prediction.shape[0]):
                # prediction_post = postprocessing(prediction[i], dataset=args.dataset)
                prediction_post = torch.sigmoid(prediction[i]).data.cpu().numpy()
                prediction_post = (prediction_post > 0.5).astype(np.float32)
                test_dice = val_dice_class(torch.from_numpy(prediction_post).permute(1, 2, 0).to(device),
                                           target[i].permute(1, 2, 0), num_class=args.num_classes)
                val_cup_dice.append(test_dice[0].data.cpu().numpy())
                val_disc_dice.append(test_dice[1].data.cpu().numpy())
                if np.sum(prediction_post[0, ...]) < 1e-4:
                    hd_OC = 100
                    asd_OC = 100
                else:
                    hd_OC = binary.hd95(np.asarray(prediction_post[0, ...], dtype=np.bool_),
                                        np.asarray(target_numpy[i, 0, ...], dtype=np.bool_))
                    asd_OC = binary.asd(np.asarray(prediction_post[0, ...], dtype=np.bool_),
                                        np.asarray(target_numpy[i, 0, ...], dtype=np.bool_))
                if np.sum(prediction_post[1, ...]) < 1e-4:
                    hd_OD = 100
                    asd_OD = 100
                else:
                    hd_OD = binary.hd95(np.asarray(prediction_post[1, ...], dtype=np.bool_),
                                        np.asarray(target_numpy[i, 1, ...], dtype=np.bool_))

                    asd_OD = binary.asd(np.asarray(prediction_post[1, ...], dtype=np.bool_),
                                        np.asarray(target_numpy[i, 1, ...], dtype=np.bool_))
                total_hd_OC.append(hd_OC)
                total_hd_OD.append(hd_OD)
                total_asd_OC.append(asd_OC)
                total_asd_OD.append(asd_OD)
                total_num += 1
                if args.save_imgs:
                    try:
                        img = imgs[i].cpu().numpy() if torch.is_tensor(imgs[i]) else imgs[i]
                        lt = target_numpy[i].cpu().numpy() if torch.is_tensor(target_numpy[i]) else target_numpy[i]
                        prob_map_for_vis_np = torch.sigmoid(prediction[i]).cpu().numpy()
                        img_save_dir = os.path.join(output_path, 'test_results')
                        if not os.path.exists(img_save_dir):
                            os.makedirs(img_save_dir, exist_ok=True)
                        save_per_img(img, img_save_dir, img_name[i], prob_map_for_vis_np, lt, mask_path=None, ext="png")
                    except Exception as e:
                        print(f"Error saving image {img_name[i]}: {e}")
                        traceback.print_exc()

    print('OC:', val_cup_dice)
    print('OD:', val_disc_dice)
    import csv
    with open(output_path + '/Dice_results.csv', 'a+') as result_file:
        wr = csv.writer(result_file, dialect='excel')
        wr.writerow(['Result in: ' + args.model_file])
        for index in range(len(val_cup_dice)):
            wr.writerow([torch.from_numpy(val_cup_dice[index]), torch.from_numpy(val_disc_dice[index])])

    val_cup_dice_mean = np.mean(val_cup_dice)
    val_disc_dice_mean = np.mean(val_disc_dice)
    total_dice_mean = np.mean(val_cup_dice + val_disc_dice)




    if args.eval_scale > 0 and args.eval_scale != args.data_size:
        scale_factor = args.eval_scale / args.data_size
        print(f'[INFO] Reporting ASD/HD95 at {args.eval_scale}x{args.eval_scale} '
              f'(scale factor={scale_factor:.3f}, native grid={args.data_size}x{args.data_size})')
        total_asd_OC = [v * scale_factor for v in total_asd_OC]
        total_asd_OD = [v * scale_factor for v in total_asd_OD]
        total_hd_OC = [v * scale_factor for v in total_hd_OC]
        total_hd_OD = [v * scale_factor for v in total_hd_OD]

    total_hd_OC_mean = np.mean(total_hd_OC)
    total_asd_OC_mean = np.mean(total_asd_OC)
    total_hd_OD_mean = np.mean(total_hd_OD)
    total_asd_OD_mean = np.mean(total_asd_OD)

    print('''\n==>val_cup_dice : {0}'''.format(val_cup_dice_mean))
    print('''\n==>val_disc_dice : {0}'''.format(val_disc_dice_mean))
    print('''\n==>val_average_dice : {0}'''.format(total_dice_mean))
    print('''\n==>ave_hd_OC : {0}'''.format(total_hd_OC_mean))
    print('''\n==>ave_hd_OD : {0}'''.format(total_hd_OD_mean))
    print('''\n==>ave_asd_OC : {0}'''.format(total_asd_OC_mean))
    print('''\n==>ave_asd_OD : {0}'''.format(total_asd_OD_mean))
    summary = {
        'test_center': args.datasetTest[0],
        'checkpoint': os.path.abspath(args.model_file),
        'input_size': args.data_size,
        'distance_evaluation_scale': args.eval_scale,
        'num_images': total_num,
        'oc_dice': float(val_cup_dice_mean),
        'od_dice': float(val_disc_dice_mean),
        'mean_dice': float(total_dice_mean),
        'oc_hd95': float(total_hd_OC_mean),
        'od_hd95': float(total_hd_OD_mean),
        'oc_asd': float(total_asd_OC_mean),
        'od_asd': float(total_asd_OD_mean),
    }
    with open(os.path.join(output_path, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    with open(osp.join(output_path, 'test' + str(args.datasetTest[0]) + '_log.csv'), 'a') as f:
        elapsed_time = (
                datetime.now(pytz.timezone('Asia/Hong_Kong')) -
                timestamp_start).total_seconds()
        log = [['batch-size: '] + [batch_size] + [args.model_file] + ['cup dice coefficence: '] + \
               [val_cup_dice_mean] + ['disc dice coefficence: '] + \
               [val_disc_dice_mean] + ['total dice coefficence: '] + \
               [total_dice_mean] + ['average_hd_OC: '] + \
               [total_hd_OC_mean] + ['average_hd_OD: '] + \
               [total_hd_OD_mean] + ['ave_asd_OC: '] + \
               [total_asd_OC_mean] + ['average_asd_OD: '] + \
               [total_asd_OD_mean] + ['elapse time: '] + \
               [elapsed_time]]
        log = map(str, log)
        f.write(','.join(log) + '\n')

    if args.save_imgs:
        img_save_root = os.path.join(output_path, 'test_results')
        print('\n==> Saved images location:\n    %s' % os.path.abspath(img_save_root))


if __name__ == '__main__':
    main()
