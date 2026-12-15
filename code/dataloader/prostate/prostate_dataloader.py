from __future__ import print_function, division
import os
import numpy as np
import SimpleITK as sitk
from torch.utils.data import Dataset
import random


PROSTATE_CENTERS = ['BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL']


def get_file_extension(filepath):
    if filepath.endswith('.nii.gz'):
        return '.nii.gz'
    elif filepath.endswith('.nii'):
        return '.nii'
    return None


def find_matching_segmentation(img_path):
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


def scan_center_data(root, center_name):
    img_list = []
    label_list = []
    center_dir = os.path.join(root, center_name)

    if not os.path.exists(center_dir):
        return img_list, label_list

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

    for case_name in sorted(case_files.keys()):
        img_file = case_files[case_name]
        img_path = os.path.join(center_name, img_file)
        full_img_path = os.path.join(root, img_path)

        seg_path = find_matching_segmentation(full_img_path)
        if seg_path:
            rel_seg_path = os.path.join(center_name, os.path.basename(seg_path))
            img_list.append(img_path)
            label_list.append(rel_seg_path)

    return img_list, label_list


class ProstateSegmentation(Dataset):
    """
    Prostate MRI segmentation dataset for multi-site domain generalization.
    Supports multi-center 3D MRI volumes sliced into 2D.
    Exactly aligned with Aegis/PROSTATE/dataloaders/PROSTATE_dataloader.py
    and Aegis/PROSTATE/dataloaders/convert_csv_to_list.py
    """

    def __init__(self,
                 base_dir='./Processed_data_nii',
                 splitid=None,
                 transform=None,
                 target_size=384,
                 phase='train',
                 ):
        if splitid is None:
            splitid = ['BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC']
        self._base_dir = base_dir
        self.splitid = splitid
        self.target_size = (target_size, target_size)
        self.transform = transform
        self.phase = phase

        self.image_pool = {}
        self.label_pool = {}
        self.img_name_pool = {}
        self.case_name_pool = {}
        self.slice_idx_pool = {}
        self.test_sample_list = []

        self.image_list = []

        for center_name in splitid:
            print('==> Loading data from center: {}'.format(center_name))
            center_imgs, center_labels = scan_center_data(self._base_dir, center_name)

            for img_path, label_path in zip(center_imgs, center_labels):
                self.image_list.append({
                    'image': img_path,
                    'label': label_path,
                    'domain': center_name
                })

        self._read_img_into_memory()

        empty_keys = [k for k in list(self.image_pool.keys()) if len(self.image_pool[k]) < 1]
        for k in empty_keys:
            del self.image_pool[k]
            del self.label_pool[k]
            del self.img_name_pool[k]
            del self.case_name_pool[k]
            del self.slice_idx_pool[k]

        # 构建测试样本列表
        if self.phase == 'test':
            for domain_name in self.image_pool:
                # 按case和slice排序
                cases = {}
                for i in range(len(self.case_name_pool[domain_name])):
                    case_name = self.case_name_pool[domain_name][i]
                    slice_idx = self.slice_idx_pool[domain_name][i]
                    if case_name not in cases:
                        cases[case_name] = []
                    cases[case_name].append((slice_idx, i))
                
                for case_name in sorted(cases.keys()):
                    slices = sorted(cases[case_name], key=lambda x: x[0])
                    for _, i in slices:
                        self.test_sample_list.append({
                            'domain': domain_name,
                            'idx': i
                        })

        print('-----Total number of slices: {:d}'.format(sum(len(v) for v in self.image_pool.values())))
        for key in self.image_pool:
            print('  {}: {} slices'.format(key, len(self.image_pool[key])))

    def __len__(self):
        if self.phase == 'test':
            return len(self.test_sample_list)
        max_len = -1
        for key in self.image_pool:
            if len(self.image_pool[key]) > max_len:
                max_len = len(self.image_pool[key])
        return max_len

    def __getitem__(self, index):
        if self.phase == 'test':
            # 测试模式：返回单个样本
            sample_info = self.test_sample_list[index]
            domain_name = sample_info['domain']
            idx = sample_info['idx']
            domain_code = list(self.image_pool.keys()).index(domain_name)
            
            _img = self.image_pool[domain_name][idx]
            _target = self.label_pool[domain_name][idx]
            _img_name = self.img_name_pool[domain_name][idx]
            _case_name = self.case_name_pool[domain_name][idx]
            _slice_idx = self.slice_idx_pool[domain_name][idx]
            
            anco_sample = {'image': _img, 'label': _target, 'img_name': _img_name, 
                         'dc': domain_code, 'case_name': _case_name, 'slice_idx': _slice_idx}
            if self.transform is not None:
                anco_sample = self.transform(anco_sample)
            return anco_sample
        
        # 训练模式：从每个域随机采样
        sample = []
        for key in self.image_pool:
            domain_code = list(self.image_pool.keys()).index(key)
            idx = np.random.choice(len(self.image_pool[key]), 1)[0]
            _img = self.image_pool[key][idx]
            _target = self.label_pool[key][idx]
            _img_name = self.img_name_pool[key][idx]
            _case_name = self.case_name_pool[key][idx]
            _slice_idx = self.slice_idx_pool[key][idx]
            anco_sample = {'image': _img, 'label': _target, 'img_name': _img_name, 
                         'dc': domain_code, 'case_name': _case_name, 'slice_idx': _slice_idx}
            if self.transform is not None:
                anco_sample = self.transform(anco_sample)
            sample.append(anco_sample)
        return sample

    def _read_img_into_memory(self):
        for item in self.image_list:
            img_path = item['image']
            label_path = item['label']
            domain_name = item['domain']

            if domain_name not in self.image_pool:
                self.image_pool[domain_name] = []
                self.label_pool[domain_name] = []
                self.img_name_pool[domain_name] = []
                self.case_name_pool[domain_name] = []
                self.slice_idx_pool[domain_name] = []

            full_img_path = os.path.join(self._base_dir, img_path)
            full_label_path = os.path.join(self._base_dir, label_path)

            img_sitk = sitk.ReadImage(full_img_path)
            label_sitk = sitk.ReadImage(full_label_path)

            img_npy = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
            label_npy = sitk.GetArrayFromImage(label_sitk).astype(np.float32)

            case_name = os.path.basename(img_path).replace('.nii.gz', '').replace('.nii', '')

            for slice_idx in range(img_npy.shape[0]):
                if label_npy[slice_idx, :, :].max() > 0:
                    img_slice = self._preprocess_slice(img_npy[slice_idx].copy())
                    label_slice = label_npy[slice_idx].copy()
                    label_slice[label_slice > 1] = 1

                    self.image_pool[domain_name].append(img_slice)
                    self.label_pool[domain_name].append(label_slice)
                    self.img_name_pool[domain_name].append(
                        os.path.basename(img_path) + '_slice{}'.format(slice_idx)
                    )
                    self.case_name_pool[domain_name].append(case_name)
                    self.slice_idx_pool[domain_name].append(slice_idx)

    def _preprocess_slice(self, x):
        mask = x > 0
        if mask.sum() == 0:
            return np.expand_dims(x, axis=0)

        y = x[mask]
        lower = np.percentile(y, 0.2)
        upper = np.percentile(y, 99.8)

        x[mask & (x < lower)] = lower
        x[mask & (x > upper)] = upper

        return np.expand_dims(x, axis=0)

    def __str__(self):
        return 'Prostate(centers=' + str(self.splitid) + ')'


if __name__ == '__main__':
    import prostate_transforms as tr
    from torch.utils.data import DataLoader
    from torchvision import transforms
    import matplotlib.pyplot as plt

    composed_transforms_tr = transforms.Compose([
        tr.RandomCrop(384),
        tr.Normalize_tf(),
        tr.ToTensor()
    ])

    dataset = ProstateSegmentation(
        base_dir='./Processed_data_nii',
        splitid=['BIDMC', 'BMC', 'HK'],
        transform=composed_transforms_tr,
        target_size=384
    )

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)

    for ii, sample in enumerate(dataloader):
        for jj in range(len(sample)):
            img = sample[jj]['image'].numpy()
            gt = sample[jj]['label'].numpy()
            print('Domain:', sample[jj]['dc'].item(), 'Image shape:', img.shape, 'Label shape:', gt.shape)
            plt.figure()
            plt.subplot(121)
            plt.imshow(img[0, 0], cmap='gray')
            plt.title('Image')
            plt.subplot(122)
            plt.imshow(gt[0, 0], cmap='gray')
            plt.title('Label')
            plt.show()
        break
