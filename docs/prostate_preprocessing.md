# Prostate MRI preprocessing

The prostate benchmark contains T2-weighted MRI volumes from six centers:
`BIDMC`, `BMC`, `HK`, `I2CVB`, `RUNMC`, and `UCL`.

## Expected files

```text
Processed_data_nii/
├── BIDMC/
│   ├── <case>.nii.gz
│   └── <case>_segmentation.nii.gz
├── BMC/
├── HK/
├── I2CVB/
├── RUNMC/
└── UCL/
```

The loader also accepts `.nii` and the suffix `_Segmentation`. Case identifiers
and axial slice indices are retained for case-level reconstruction at test time.

## Processing used by the released implementation

1. Read each image and binary prostate mask with SimpleITK.
2. Retain slices whose ground-truth mask contains prostate foreground. This is
   the protocol used by the reported implementation; it should be considered
   when comparing against pipelines that evaluate every volume slice.
3. On each retained image slice, compute the 0.2th and 99.8th percentiles over
   positive-intensity pixels and clip positive pixels to this interval.
4. Resize images and masks to `384 x 384` using bilinear and nearest-neighbor
   interpolation, respectively.
5. Apply per-slice z-score normalization and binarize the prostate mask.
6. Keep the segmentation-network input as one channel. Only the copy passed to
   ImageNet-pretrained VGG16 during initial pseudo-domain discovery is repeated
   to three channels.
7. Preserve center, case identifier, and slice index. Predictions are grouped
   by case and reconstructed for case-level 3D evaluation.

## Structure augmentation

The prostate-specific projector estimates the center from the foreground-mask
centroid. Its radial scale is the 95th percentile of foreground distances from
the centroid, and the protected inner radius is `0.4` times this scale. This is
a prostate-specific parameterization rather than the optic-cup-centered fundus
projection.

Generate offline augmentations for a training split with:

```bash
python code/preprocess_prostate_struct_aug.py \
  --data_dir /path/to/Processed_data_nii \
  --centers BMC HK I2CVB RUNMC UCL \
  --ball_curve 0.5 \
  --img_size 384
```

Ground-truth masks are used to derive training-time augmentation geometry. No
mask or structure-projection module is required during inference.

## Data availability

Medical images are not redistributed unless their original licenses explicitly
permit redistribution. Obtain each source dataset from its official provider,
then arrange it in the structure above. The six-center identifiers and LODO
commands are retained to make the experimental split explicit.

