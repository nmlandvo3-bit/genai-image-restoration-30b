# Dataset Provenance

## Overview

This academic computer vision project uses image
restoration benchmarks and locally generated synthetic
degradation datasets for model development and evaluation.

The original development datasets are maintained
separately from the deployment repository.

## DIV2K

- Acquisition platform: Hugging Face
- Repository: yangtao9009/DIV2K
- Recorded split: train
- Recorded download archive: DIV2K_train.zip
- Acquisition scripts:
  - download_experiment_9_div2k.py
  - experiment_14b_download_clean_pool.py

Acquisition source:

https://huggingface.co/datasets/yangtao9009/DIV2K

Original dataset provider:

https://data.vision.ee.ethz.ch/cvl/DIV2K/

### Attribution

Eirikur Agustsson and Radu Timofte.

NTIRE 2017 Challenge on Single Image Super-Resolution:
Dataset and Study.

CVPR Workshops, 2017.

Radu Timofte, Eirikur Agustsson, Luc Van Gool,
Ming-Hsuan Yang, Lei Zhang, Bee Lim, and others.

NTIRE 2017 Challenge on Single Image Super-Resolution:
Methods and Results.

CVPR Workshops, 2017.

### Usage and Licensing

DIV2K is provided for academic research purposes.
Copyright remains with the original image owners.

Access through a third-party mirror does not establish
additional redistribution permissions.

The original provider's terms should be consulted
before redistributing source or derived images.

## Flickr2K

Flickr2K is referenced in the development scripts
for detector evaluation, hard-negative mining,
clean-image safety testing and restoration holdouts.

Its exact acquisition archive and redistribution
permissions remain unconfirmed.

Upstream project reference:

https://github.com/LimBee/NTIRE2017

This reference identifies the original project,
not a verified acquisition source for this implementation.

## ImageNet

ImageNet is referenced in the damage detector and
classifier development scripts.

The exact pretrained-weight configuration and
associated terms require further verification.

## Synthetic Degradation Generation

The experimental workflow includes locally generated
image degradation patterns covering:

- Noise and artifacts.
- Localized blur.
- Scratches.
- Missing regions.
- Irregular missing regions.
- Clean-image controls.

Synthetic degradation does not automatically remove
copyright or usage restrictions associated with
the underlying source photographs.

## Evaluation Partitions

The 29A classifier experiment recorded:

| Partition | Samples |
|---|---:|
| Training | 20,000 |
| Validation | 1,251 |
| Final test | 1,249 |

These are experimental sample counts and should
not be interpreted as counts of unique source images.

Additional specialist experiments used separate
documented holdout protocols.

See the [experimental evidence](evidence/README.md)
for the associated evaluation records.

## Publication Status

| Resource | Status |
|---|---|
| DIV2K acquisition identifier | Confirmed |
| DIV2K original usage terms | Identified |
| Flickr2K acquisition source | Pending verification |
| Demonstration image permissions | Pending verification |
| Pretrained weight redistribution | Pending verification |
| Fine-tuned weight redistribution | Pending verification |

This document records known provenance and outstanding
publication questions. It does not grant additional
rights to third-party resources.
