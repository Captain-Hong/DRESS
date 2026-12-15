# DRESS

This repository provides the implementation of **DRESS: Domain Repartitioning with Structure and Style Augmentation for Domain Generalization in Medical Image Segmentation**.

The framework is evaluated on two 2D segmentation tasks: fundus optic cup/disc segmentation and prostate MRI segmentation. The repository includes shared DRESS components together with task-specific data loading, preprocessing, structure augmentation, training, and evaluation pipelines for both benchmarks.

The fundus implementation is presented as the primary reference example. The prostate implementation demonstrates the adaptation of the same framework to grayscale MRI slices using task-specific preprocessing, a single-class output, prostate-centered geometric parameterization, and case-level 3D evaluation.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

The first training run may download ImageNet-pretrained VGG16 weights through `torchvision`. In an offline environment, place the checkpoint in the standard PyTorch cache before training.

## Implemented benchmarks

| Property | Fundus | Prostate MRI |
|---|---|---|
| Centers | 4 integer domains | BIDMC, BMC, HK, I2CVB, RUNMC, UCL |
| Network input | RGB, 3 channels | Grayscale, 1 channel |
| Input size | 256 x 256 | 384 x 384 |
| Segmentation output | OC and OD | Binary prostate |
| Structure reference | Optic-cup center/radius | Prostate centroid and radial scale |
| Evaluation unit | 2D image | Reconstructed 3D case |

The two implementations share the DRESS learning framework but do not use identical data processing or anatomical parameterization.

## Fundus benchmark

The four-center benchmark is assembled from Drishti-GS, RIM-ONE-r3, REFUGE-train, and REFUGE-val. Medical images and masks are not redistributed.

```text
imagedata/
├── Domain1/{train,test}/{image,mask}/
├── Domain2/{train,test}/{image,mask}/
├── Domain3/{train,test}/{image,mask}/
├── Domain4/{train,test}/{image,mask}/
└── struct_aug/Domain{1,2,3,4}/train/{image,mask}/
```

Images are loaded as RGB and resized to `256 x 256`. Masks use `0` for background, `127` for optic cup, and `255` for the non-cup optic-disc region. They are converted to nested OC and OD binary channels.

Generate structure-augmented training pairs:

```bash
python code/preprocess_struct_aug.py \
  --data_dir /path/to/imagedata \
  --output_dir /path/to/imagedata/struct_aug \
  --domains 1 2 3 4 \
  --ball_curve 0.5 \
  --img_size 256
```

Example LODO training and evaluation with Center 1 held out:

```bash
python code/dress_core.py \
  --data_dir /path/to/imagedata \
  --struct_aug_dir /path/to/imagedata/struct_aug \
  --datasetTrain 2 3 4 \
  --datasetTest 1 \
  --exp_dir outputs/fundus_center1 \
  --gpu 0

python code/test.py \
  --data_dir /path/to/imagedata \
  --datasetTest 1 \
  --model-file /path/to/best_model.pth \
  --device cuda:0 \
  --output-dir outputs/fundus_center1_test
```

## Prostate MRI benchmark

The prostate benchmark contains T2-weighted MRI volumes from six centers. The expected file organization is:

```text
Processed_data_nii/
├── BIDMC/{<case>.nii.gz,<case>_segmentation.nii.gz}
├── BMC/{...}
├── HK/{...}
├── I2CVB/{...}
├── RUNMC/{...}
└── UCL/{...}
```

The segmentation network receives single-channel `384 x 384` slices. After positive-intensity percentile clipping, slices are resized and normalized per slice. The single-channel image is repeated to three channels **only** for the ImageNet-pretrained VGG16 feature extractor used in initial pseudo-domain discovery; it is not repeated for the segmentation encoder.

Only slices containing prostate foreground are retained by the released experimental loader. Center names, case identifiers, and axial slice indices are preserved, and test predictions are grouped for case-level 3D evaluation. Full preprocessing details are provided in [`docs/prostate_preprocessing.md`](docs/prostate_preprocessing.md).

Generate prostate-specific structure augmentations for the BIDMC-held-out fold:

```bash
python code/preprocess_prostate_struct_aug.py \
  --data_dir /path/to/Processed_data_nii \
  --centers BMC HK I2CVB RUNMC UCL \
  --ball_curve 0.5 \
  --img_size 384
```

Train and evaluate that fold:

```bash
python code/train_prostate.py \
  --data_dir /path/to/Processed_data_nii \
  --struct_aug_dir /path/to/Processed_data_nii/struct_aug \
  --datasetTrain BMC HK I2CVB RUNMC UCL \
  --datasetTest BIDMC \
  --exp_dir outputs/prostate_bidmc \
  --gpu 0

python code/test_prostate.py \
  --data_dir /path/to/Processed_data_nii \
  --datasetTest BIDMC \
  --resume /path/to/best_model.pth \
  --exp_dir outputs/prostate_bidmc_test \
  --gpu 0
```

Repeat the split by holding out each of `BMC`, `HK`, `I2CVB`, `RUNMC`, and `UCL` in turn and using the remaining five centers for training.

## Prostate preprocessing

The implemented preprocessing follows these steps:

1. Read paired MRI and binary prostate-mask NIfTI volumes while preserving case identifiers and slice indices.
2. Retain slices containing prostate foreground.
3. Clip positive image intensities at the 0.2th and 99.8th percentiles.
4. Resize images and masks to `384 x 384` using bilinear and nearest-neighbor interpolation, respectively.
5. Apply per-slice z-score normalization and retain a one-channel image and one-channel binary target.
6. Repeat the normalized slice to three channels only for VGG16 initial domain discovery.
7. Reassemble ordered slice predictions by case for 3D evaluation.

The prostate structure projector estimates its center from the prostate-mask centroid. The radial scale is the 95th percentile of foreground distances, and the protected inner radius is `0.4` times that scale.

## Configuration

Reference settings used by the two implementations are collected in `code/configs/fundus.yaml` and `code/configs/prostate.yaml`. These files document the reported defaults. Command-line arguments remain the authoritative runtime interface for the released scripts.

## Repository layout

```text
code/
├── dress_core.py                         Fundus DRESS training
├── test.py                               Fundus deployment evaluation
├── train_prostate.py                     Prostate DRESS training
├── test_prostate.py                      Prostate case-level evaluation
├── preprocess_struct_aug.py              Fundus StrA preprocessing
├── preprocess_prostate_struct_aug.py     Prostate StrA preprocessing
├── configs/{fundus,prostate}.yaml
├── dataloader/ms_fundus/
├── dataloader/prostate/
├── models/
└── utils/{utils_fundus,utils_prostate}.py
docs/
├── data_preparation.md
└── prostate_preprocessing.md
```

## Reproducibility scope and limitations

- The repository includes task-specific training, structure-augmentation, and evaluation code for both reported benchmarks.
- The prostate adaptation is not simply the fundus loader applied to replicated grayscale channels. It uses a one-channel segmentation input, one output class, a prostate-specific projector, and case-level 3D evaluation.
- K-means remains sensitive to initialization, candidate cluster count, and representation quality.
- StrA uses training masks to estimate geometric parameters and assumes that a meaningful center and radial scale can be derived.
- Dataset files are not redistributed unless the original licenses explicitly permit redistribution. Users must obtain the source datasets from their official providers.
- Dependency lower bounds are supplied, but a fully locked original software environment is not currently available.

## Acknowledgements

This implementation builds on the code structure of [CDDSA/DAG4MIA](https://github.com/HiLab-git/DAG4MIA) and [SDNet](https://github.com/spthermo/SDNet). Consult the licenses and citation requirements of the source datasets and third-party projects before use.

## Citation

The manuscript is under revision. Verified publication metadata and a BibTeX entry will be added when available.
