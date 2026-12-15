# Data preparation

This repository contains separate data adapters for the fundus and prostate
benchmarks. The DRESS optimization framework is shared, but label semantics,
input resolution, structure augmentation, and evaluation are task-specific.

## Fundus

Fundus RGB images use `256 x 256` inputs and two nested binary targets: optic
cup and optic disc. See the root README for the four-center PNG layout and the
offline structure-augmentation command.

## Prostate

Prostate MRI uses single-channel `384 x 384` slices, one binary target, six
named centers, and case-level 3D evaluation. See
[`prostate_preprocessing.md`](prostate_preprocessing.md) for file naming,
intensity processing, VGG16 channel replication, and structure augmentation.

