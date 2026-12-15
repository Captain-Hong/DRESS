from __future__ import print_function, division
import os
import sys
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from glob import glob
import random
import copy


class FundusSegmentation(Dataset):
    """
    Fundus segmentation dataset
    including 4 domain dataset
    one for test others for training
    """

    def __init__(self,
                 base_dir=None,
                 phase='train',
                 splitid=[2, 3, 4],
                 transform=None,
                 state='train',
                 load_in_memory=True,
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        :param load_in_memory: If false, load samples lazily to reduce memory use.
        """
        # super().__init__()
        self.state = state
        self.load_in_memory = load_in_memory
        if base_dir is None:
            base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'imagedata')
        self._base_dir = base_dir.rstrip('/') + '/' if not base_dir.endswith('/') else base_dir
        self.image_list = []
        self.phase = phase
        self.image_pool = {'DGS':[], 'REF':[], 'RIM':[], 'REF_val':[]}
        self.label_pool = {'DGS':[], 'REF':[], 'RIM':[], 'REF_val':[]}
        self.img_name_pool = {'DGS':[], 'REF':[], 'RIM':[], 'REF_val':[]}

        self.flags_DGS = ['gd', 'nd']
        self.flags_REF = ['g', 'n']
        self.flags_RIM = ['G', 'N', 'S']
        self.flags_REF_val = ['V']
        self.splitid = splitid
        SEED = 1212
        random.seed(SEED)
        for id in splitid:
            self._image_dir = os.path.join(self._base_dir, 'Domain'+str(id), phase, 'image/')
            print('==> Loading {} data from: {}'.format(phase, self._image_dir))

            imagelist = glob(self._image_dir + '*.png')
            mask_dir = os.path.join(self._base_dir, 'Domain' + str(id), phase, 'mask')
            for image_path in imagelist:

                basename = os.path.basename(image_path)
                gt_path = os.path.join(mask_dir, basename.replace('.png', '_mask.png'))
                self.image_list.append({'image': image_path, 'label': gt_path})

        self.transform = transform
        if self.load_in_memory:
            self._read_img_into_memory()
        else:
            self._build_path_pools()
        for key in list(self.image_pool.keys()):
            if len(self.image_pool[key]) < 1:
                del self.image_pool[key]
                del self.label_pool[key]
                del self.img_name_pool[key]
                break
        for key in self.image_pool:
            if len(self.image_pool[key]) < 1:
                del self.image_pool[key]
                del self.label_pool[key]
                del self.img_name_pool[key]
                break
        for key in self.image_pool:
            if len(self.image_pool[key]) < 1:
                del self.image_pool[key]
                del self.label_pool[key]
                del self.img_name_pool[key]
                break
        # Display stats
        print('-----Total number of images in {}: {:d}'.format(phase, len(self.image_list)))

    def __len__(self):
        max = -1
        for key in self.image_pool:
             if len(self.image_pool[key])>max:
                 max = len(self.image_pool[key])
        return max

    def _load_one_item(self, image_path, label_path):
        """Load one image-mask pair lazily and resize it directly to 256x256."""

        _img = Image.open(image_path).convert('RGB').resize((256, 256), Image.LANCZOS)
        _target = Image.open(label_path)
        if _target.mode == 'RGB':
            _target = _target.convert('L')
        if self.state != 'prediction':
            _target = _target.resize((256, 256))
        return _img, _target

    def __getitem__(self, index):
        if self.phase != 'test':
            sample = []
            for key in self.image_pool:
                domain_code = list(self.image_pool.keys()).index(key)
                idx = np.random.choice(len(self.image_pool[key]), 1)[0]
                _img = self.image_pool[key][idx]
                _target = self.label_pool[key][idx]
                _img_name = self.img_name_pool[key][idx]
                if not self.load_in_memory:
                    _img, _target = self._load_one_item(_img, _target)
                anco_sample = {'image': _img, 'label': _target, 'img_name': _img_name, 'dc': domain_code }
                if self.transform is not None:
                    anco_sample = self.transform(anco_sample)
                sample.append(anco_sample)
        else:
            sample = []
            for key in self.image_pool:
                try:
                    domain_code = list(self.image_pool.keys()).index(key)
                    _img = self.image_pool[key][index]
                    _target = self.label_pool[key][index]
                    _img_name = self.img_name_pool[key][index]
                    if not self.load_in_memory:
                        _img, _target = self._load_one_item(_img, _target)
                    anco_sample = {'image': _img, 'label': _target, 'img_name': _img_name, 'dc': domain_code }
                except Exception:
                    continue
                if self.transform is not None:
                    anco_sample = self.transform(anco_sample)
                sample.append(anco_sample)
        return sample

    def _read_img_into_memory(self):
        img_num = len(self.image_list)
        for index in range(img_num):
            basename = os.path.basename(self.image_list[index]['image'])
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
                print("[ERROR:] Unknown dataset!")
                return 0

            self.image_pool[Flag].append(
                Image.open(self.image_list[index]['image']).convert('RGB').resize((256, 256), Image.LANCZOS))
            _target = Image.open(self.image_list[index]['label'])

            if _target.mode == 'RGB':
                _target = _target.convert('L')
            if self.state != 'prediction':
                _target = _target.resize((256, 256))
            # print(_target.size)
            # print(_target.mode)
            self.label_pool[Flag].append(_target)
            # if self.split[0:4] in 'test':
            _img_name = self.image_list[index]['image'].split('/')[-1]
            self.img_name_pool[Flag].append(_img_name)

    def _build_path_pools(self):
        """Store paths for lazy loading without decoding images."""
        for index in range(len(self.image_list)):
            basename = os.path.basename(self.image_list[index]['image'])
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
                print("[ERROR:] Unknown dataset!")
                return
            self.image_pool[Flag].append(self.image_list[index]['image'])
            self.label_pool[Flag].append(self.image_list[index]['label'])
            self.img_name_pool[Flag].append(self.image_list[index]['image'].split('/')[-1])

    def __str__(self):
        return 'Fundus(phase=' + self.phase+str(args.datasetTest[0]) + ')'


if __name__ == '__main__':
    import dataloader.ms_fundus.fundus_transforms as tr
    from dataloader.utils import decode_segmap
    from torch.utils.data import DataLoader
    from torchvision import transforms
    import matplotlib.pyplot as plt

    composed_transforms_tr = transforms.Compose([
        tr.RandomSizedCrop(512),
        tr.RandomRotate(15),
        tr.Normalize_tf(),
        tr.ToTensor()])

    voc_train = FundusSegmentation(phase='train', splitid=[1],
                                   transform=composed_transforms_tr)

    dataloader = DataLoader(voc_train, batch_size=5, shuffle=True, num_workers=2)

    for ii, sample in enumerate(dataloader):
        for jj in range(sample[0]["image"].size()[0]):
            img = sample[0]['image'].numpy()
            gt = sample[0]['label'].numpy()
            segmap = np.transpose(gt[jj], axes=[1, 2, 0]).astype(np.uint8)
            img_tmp = np.transpose((img[jj]+1.0)*128, axes=[1, 2, 0]).astype(np.uint8)
            plt.figure()
            plt.title('display')
            plt.subplot(221)
            plt.imshow(img_tmp)
            plt.subplot(222)
            plt.imshow(segmap[..., 0])
            plt.subplot(223)
            plt.imshow(segmap[..., 1])

            break
    plt.show(block=True)
