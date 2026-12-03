# Third-Party Components and Attribution

This academic project builds upon established
computer vision architectures, open-source software
and external research datasets.

Third-party components retain their respective
copyright and licensing requirements.

## Restormer

Restormer: Efficient Transformer for High-Resolution
Image Restoration.

Syed Waqas Zamir, Aditya Arora, Salman Khan,
Munawar Hayat, Fahad Shahbaz Khan,
and Ming-Hsuan Yang.

CVPR, 2022.

Upstream repository:

https://github.com/swz30/Restormer

Restormer is used as the foundation for the project's
fine-tuned denoising and deblurring specialists.

The bundled Restormer source code includes its
original MIT license.

Copyright (c) 2022 Syed Waqas Zamir and contributors.

[Bundled MIT License](external/Restormer/LICENSE.md)

Pretrained checkpoints and fine-tuned model weights
require separate consideration of applicable
redistribution permissions.

## ResNet18

The damage classifier uses a mask-aware adaptation
of the ResNet18 architecture.

Reference:

Kaiming He, Xiangyu Zhang, Shaoqing Ren,
and Jian Sun.

Deep Residual Learning for Image Recognition.

CVPR, 2016.

## OpenCV

OpenCV provides the classical image inpainting
implementations used by the system:

- Navier-Stokes inpainting.
- Telea inpainting.

Upstream repository:

https://github.com/opencv/opencv

## PyTorch

PyTorch provides the deep learning training and
inference framework.

https://github.com/pytorch/pytorch

## Additional Dependencies

The project also uses supporting Python libraries
listed in [requirements.txt](requirements.txt).

Each dependency remains subject to its own
applicable license.

## Datasets

The project references DIV2K, Flickr2K and ImageNet
resources during development and evaluation.

See [Dataset Provenance](docs/DATASET_PROVENANCE.md)
for confirmed acquisition details and unresolved
redistribution questions.

## Scope of Attribution

The project integrates and adapts existing research
architectures and restoration methods.

It does not claim authorship of Restormer, ResNet18,
OpenCV or other upstream implementations.

No repository-wide permission to redistribute
third-party images or model weights is implied
by this document.
