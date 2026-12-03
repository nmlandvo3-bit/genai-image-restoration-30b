# Multi-Specialist AI Image Restoration

**30B System Release**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![Git LFS](https://img.shields.io/badge/Git_LFS-333333)

A modular computer vision system that automatically
detects image damage, localizes damaged regions,
classifies degradation types and routes images
to appropriate restoration specialists.

The system combines deep learning, transformer-based
image restoration and classical computer vision
with a deployable desktop application.

The identifier 30B refers to the experimental
system release, not a model parameter count.

**Quick links:** [Demo Results](#demo-results) |
[Evaluation](#quantitative-evaluation) |
[Installation](#quick-start) |
[System Architecture](#system-architecture)

## Project Highlights

| Achievement | Recorded result |
|---|---|
| Supported image categories | 6 |
| Learned model components | 4 |
| Classifier training samples | 20,000 |
| Final test specialist routing | 97.84% (1,222/1,249) |
| Historical 29F integration routing | 98.89% (178/180) |
| Historical 29F successful executions | 180/180 |
| 30B noise specialist validation PSNR | 32.755 dB |
| Historical clean-image preservation | 360/360 evaluation instances |
| Scratch restoration PSNR improvement | +10.68 dB |
| Release integrity verification | 7/7 files |

These results come from different experimental
stages and evaluation protocols. The 29F integration
evaluation predates the upgraded 30B noise specialist.

## Table of Contents

- [Individual Contributions](#individual-contributions)
- [Documentation and Attribution](#documentation-and-attribution)
- [Demo Results](#demo-results)
- [Capabilities](#capabilities)
- [System Architecture](#system-architecture)
- [Main Models](#main-models)
- [30B Noise Upgrade](#30b-noise-upgrade)
- [Quick Start](#quick-start)
- [GUI](#gui)
- [Command-Line Usage](#command-line-usage)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Model Integrity](#model-integrity)
- [Validation](#validation)
- [Quantitative Evaluation](#quantitative-evaluation)
- [Limitations](#limitations)
- [Third-Party Components](#third-party-components)
- [Portfolio Summary](#portfolio-summary)

## Demo Results

Representative results from the six supported
image categories.

Each example includes the original input,
restored output and predicted damage mask.

| Input image | Restored output | Predicted mask |
|---|---|---|
| **Clean** | Preserve original | [Report](example_results/01_clean_report.json) |
| ![Clean input](demo_images/01_clean_input.png) | ![Clean restored](example_results/01_clean_restored.png) | ![Clean predicted mask](example_results/01_clean_mask.png) |
| **Noise** | 30B Restormer | [Report](example_results/02_noise_report.json) |
| ![Noise input](demo_images/02_noise_input.png) | ![Noise restored](example_results/02_noise_restored.png) | ![Noise predicted mask](example_results/02_noise_mask.png) |
| **Blur** | 29B Restormer | [Report](example_results/03_blur_report.json) |
| ![Blur input](demo_images/03_blur_input.png) | ![Blur restored](example_results/03_blur_restored.png) | ![Blur predicted mask](example_results/03_blur_mask.png) |
| **Scratch** | Navier-Stokes | [Report](example_results/04_scratch_report.json) |
| ![Scratch input](demo_images/04_scratch_input.png) | ![Scratch restored](example_results/04_scratch_restored.png) | ![Scratch predicted mask](example_results/04_scratch_mask.png) |
| **Missing region** | Telea | [Report](example_results/05_missing_report.json) |
| ![Missing region input](demo_images/05_missing_input.png) | ![Missing region restored](example_results/05_missing_restored.png) | ![Missing region predicted mask](example_results/05_missing_mask.png) |
| **Irregular region** | Telea | [Report](example_results/06_irregular_report.json) |
| ![Irregular region input](demo_images/06_irregular_input.png) | ![Irregular region restored](example_results/06_irregular_restored.png) | ![Irregular region predicted mask](example_results/06_irregular_mask.png) |

These are representative demonstration cases,
not a statistical estimate of test-set accuracy.

## Capabilities

The system currently supports six routes:

| Damage type | Restoration method |
|---|---|
| Clean image | Preserve original |
| Noise | 30B fine-tuned Restormer denoiser |
| Blur | Fine-tuned Restormer deblur model |
| Scratch | OpenCV Navier-Stokes inpainting |
| Missing region | OpenCV Telea inpainting |
| Irregular missing region | OpenCV Telea inpainting |

The system also generates a predicted damage mask showing where damage was detected.

## System Architecture

The system combines damage detection, localization,
classification and specialist image restoration.

```mermaid
flowchart TD
    A[Input RGB Image] --> B[28J Damage Detector]
    B --> C[Predicted Damage Mask]
    C --> D{Damage Fraction >= 0.0025?}

    D -->|No| E[Preserve Original]
    D -->|Yes| F[29A Mask-Aware ResNet18]

    F -->|Clean| E
    F -->|Noise| G[30B Fine-Tuned Restormer]
    F -->|Blur| H[29B Fine-Tuned Restormer]
    F -->|Scratch| I[Navier-Stokes Inpainting]
    F -->|Missing or Irregular| J[Telea Inpainting]

    E --> K[Final Output]
    G --> K
    H --> K
    I --> K
    J --> K

    K --> L[Restored Image]
    K --> M[Predicted Damage Mask]
    K --> N[JSON Diagnostic Report]
```

### Detector Configuration

| Parameter | Value |
|---|---|
| Architecture | DamageUNetImproved |
| Base channels | 48 |
| Detector input resolution | 512 x 512 |
| Native tile size | 640 |
| Tile overlap | 12.5% |
| Pixel mask threshold | 0.5 |
| Damage-area routing gate | 0.0025 |

### Classifier Configuration

| Parameter | Value |
|---|---|
| Architecture | Mask-aware ResNet18 |
| Input channels | 4 |
| Input representation | RGB + damage mask |
| Input resolution | 320 x 320 |
| Supported classes | 6 |
| Selected checkpoint | Epoch 18 |

### Specialist Configuration

| Category | Restoration method | Localization |
|---|---|---|
| Clean | Preserve original | Not applicable |
| Noise | 30B fine-tuned Restormer | Feathered predicted mask |
| Blur | 29B fine-tuned Restormer | Hard binary predicted mask |
| Scratch | Navier-Stokes, radius 7 | Predicted mask |
| Missing | Telea, radius 15 | Predicted mask |
| Irregular | Telea, radius 15 | Predicted mask |

The blur specialist uses a tile size of 512
with an overlap of 32 pixels.

The system supports six image categories and
five operational routes because missing and
irregular regions share the Telea specialist.

## Main Models

The system uses four learned models:

1. **28J Damage Detector**
   - U-Net-style damage localization model
   - Trained to predict damaged image regions

2. **29A Damage Classifier**
   - Mask-aware ResNet18 classifier
   - Classes:
     - clean
     - noise
     - blur
     - scratch
     - missing
     - irregular

3. **29B Deblur Specialist**
   - Fine-tuned Restormer
   - Used for localized blur restoration

4. **30B Noise Specialist**
   - Fine-tuned Restormer
   - Improved to support a broader range of noise patterns

The system also uses OpenCV classical inpainting for scratches and missing regions.

## 30B Noise Upgrade

The original denoising branch used a pretrained blind Gaussian Restormer denoiser.

Testing showed that it struggled with some unseen noise patterns, particularly strong localized colored noise.

A new 30B Restormer noise specialist was therefore fine-tuned using a broader synthetic noise dataset containing:

- Gaussian noise
- colored RGB noise
- salt-and-pepper noise
- speckle noise
- Poisson noise
- JPEG artifacts
- localized colored noise
- mixed noise combinations

The selected checkpoint was from Epoch 3 with:

```text
Validation PSNR: 32.755 dB
```

## Quick Start

### Requirements

Recommended environment:

- Windows 10 or Windows 11
- Python 3.11 or newer
- Git
- Git LFS
- NVIDIA GPU with CUDA support recommended
- Sufficient storage for the model checkpoints

The model checkpoints are stored using Git LFS.

### Fresh PC Setup

Clone the repository:

```powershell
git clone https://github.com/nmlandvo3-bit/genai-image-restoration-30b.git
cd genai-image-restoration-30b
```

Make sure Git LFS is installed and pull the model files:

```powershell
git lfs install
git lfs pull
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required Python packages:

```powershell
pip install -r requirements.txt
```

Launch the GUI:

```powershell
python restoration_gui_30b.py
```

### Verify the Model Files

After `git lfs pull`, the following model files should exist:

```text
models/experiment_28j_release/damage_detector_28j_final.pt
models/experiment_29a_damage_classifier/best_mask_aware_resnet18.pt
models/experiment_29b_deblur_specialist/best_motion_gaussian_finetune.pt
models/experiment_30b_noise_specialist/best_noise_specialist.pt
```

If these files are missing or extremely small, run:

```powershell
git lfs pull
```

again before launching the application.

## GUI

The project includes a Tkinter GUI with:

- image selection
- original image preview
- restored image preview
- predicted damage-mask preview
- detected damage type
- classifier confidence
- selected specialist
- damage-area percentage
- processing time
- output saving

Run the GUI with:

```powershell
python restoration_gui_30b.py
```

### GUI Demonstrations

The desktop application provides side-by-side previews
of the original image, restored output and predicted
damage mask, together with restoration diagnostics.

The following screenshots show actual completed
executions of the 30B application.

| Application demonstration | Application demonstration |
|---|---|
| **Clean** | **Noise** |
| ![Clean GUI](docs/assets/gui_clean_preserve.png) | ![Noise GUI](docs/assets/gui_noise_restoration.png) |
| Preserve original | 30B Restormer |
| **Blur** | **Scratch** |
| ![Blur GUI](docs/assets/gui_blur_restoration.png) | ![Scratch GUI](docs/assets/gui_scratch_restoration.png) |
| 29B Restormer | Navier-Stokes |
| **Missing region** | **Irregular missing region** |
| ![Missing region GUI](docs/assets/gui_missing_restoration.png) | ![Irregular missing region GUI](docs/assets/gui_irregular_missing_restoration.png) |
| Telea | Telea |

### Observed GUI Execution Results

| Category | Displayed confidence | Damage area | Processing time |
|---|---:|---:|---:|
| Clean | 100.00% | 0.000% | 5.2 s |
| Noise | 98.17% | 1.421% | 13.8 s |
| Blur | 99.09% | 1.680% | 8.6 s |
| Scratch | 94.61% | 6.517% | 5.5 s |
| Missing region | 92.18% | 2.625% | 5.4 s |
| Irregular missing region | 88.22% | 1.178% | 5.5 s |

All six demonstration executions completed successfully.

Processing times represent individual GUI executions
on 512 x 512 demonstration images, not averaged
performance benchmarks. Displayed confidence is not
a guarantee of prediction correctness.

## Command-Line Usage

Example:

```powershell
python scripts/final_multispecialist_restoration_pipeline_30b.py `
    --input "example.png" `
    --output "restored.png" `
    --mask-output "mask.png" `
    --report "report.json"
```

## Project Structure

```text
genai-restoration-30b-production/
│
├── restoration_gui_30b.py
├── README.md
├── requirements.txt
├── THIRD_PARTY_NOTICES.md
├── RELEASE_MANIFEST.txt
├── .gitignore
├── .gitattributes
│
├── scripts/
│   ├── final_multispecialist_restoration_pipeline_30b.py
│   ├── final_restoration_pipeline.py
│   ├── experiment_11c_train_improved_detector.py
│   ├── experiment_29a_4_predicted_mask_validation.py
│   └── experiment_29b_c2_development_benchmark.py
│
├── models/
│   ├── experiment_28j_release/
│   ├── experiment_29a_damage_classifier/
│   ├── experiment_29b_deblur_specialist/
│   └── experiment_30b_noise_specialist/
│
├── external/
│   └── Restormer/
│
├── demo_images/
│   ├── 01_clean_input.png
│   ├── 02_noise_input.png
│   ├── 03_blur_input.png
│   ├── 04_scratch_input.png
│   ├── 05_missing_input.png
│   └── 06_irregular_input.png
│
└── example_results/
    ├── 01_clean_restored.png
    ├── 01_clean_mask.png
    ├── 01_clean_report.json
    ├── 02_noise_restored.png
    ├── 02_noise_mask.png
    ├── 02_noise_report.json
    ├── 03_blur_restored.png
    ├── 03_blur_mask.png
    ├── 03_blur_report.json
    ├── 04_scratch_restored.png
    ├── 04_scratch_mask.png
    ├── 04_scratch_report.json
    ├── 05_missing_restored.png
    ├── 05_missing_mask.png
    ├── 05_missing_report.json
    ├── 06_irregular_restored.png
    ├── 06_irregular_mask.png
    └── 06_irregular_report.json
```

## Installation

Create a Python environment and install the dependencies:

```powershell
pip install -r requirements.txt
```

CUDA-enabled PyTorch is strongly recommended.

The system was developed and tested using an NVIDIA RTX GPU.

## Model Integrity

SHA256 hashes are used as digital fingerprints for important model and pipeline files.

The 30B denoiser checkpoint currently has:

```text
7f715c0b0afe714716bf7883db59e6730981783ab9691c828ca1c813cfa31c0f
```

Additional verified production hashes are recorded in `RELEASE_MANIFEST.txt`.

## Validation

The packaged system has been manually smoke-tested across all six routes:

```text
Clean     -> Preserve
Noise     -> 30B Restormer
Blur      -> 29B Restormer
Scratch   -> Navier-Stokes
Missing   -> Telea
Irregular -> Telea
```

## Quantitative Evaluation

### 28J Damage Detector

The final detector uses the AE Epoch 2 checkpoint
with a frozen routing gate of 0.0025.

| Evaluation | Result |
|---|---:|
| Development clean false routes | 13/1,000 |
| Development damage detection recall | 92.00% |
| Development mean damaged IoU | 78.06% |
| Final clean confirmation false routes | 0/250 |
| Production routing parity mismatches | 0/1,050 |

The corrected production parity evaluation reused
recorded inference measurements at the frozen gate.

### 29A Mask-Aware Damage Classifier

The four-channel ResNet18 classifier uses RGB
images and damage masks.

| Dataset partition | Samples |
|---|---:|
| Training | 20,000 |
| Validation | 1,251 |
| Final test | 1,249 |

Selected checkpoint: Epoch 18.

| Evaluation | Exact classification | Macro F1 | Specialist routing |
|---|---:|---:|---:|
| Validation - ground-truth masks | 95.20% | 92.09% | N/A |
| Validation - predicted masks | 94.16% | 91.14% | 98.32% |
| Final test - predicted masks | 93.43% | 89.44% | 97.84% |
| External synthetic evaluation | 72.00% | 77.41% | 74.00% |

The final test achieved 99.47% damage detection
recall and a 0.20% clean-image false-route rate.

The external evaluation contained 50 damaged
images and resulted in PASS_WITH_EXTERNAL_WARNING.

![29A final test confusion matrix](docs/assets/29a_confusion_matrix.png)

*Figure: Experiment 29A-5B final test confusion matrix.
Cells show counts and row-normalized percentages.*

### 29B Fine-Tuned Deblur Specialist

The selected Epoch 12 checkpoint was evaluated on
61 holdout samples originating from 18 sources.

| Method | Mean damaged-region PSNR |
|---|---:|
| Damaged input | 22.000 dB |
| Pretrained Restormer | 22.106 dB |
| Fine-tuned Restormer | 24.821 dB |

The fine-tuned model outperformed the pretrained
model on 59 of 61 samples (96.72%).

Mean PSNR gain over pretrained Restormer:
+2.715 dB.

This experiment used ground-truth-mask localized
restoration. Production-style predicted-mask
evaluation is reported separately below.

### Historical Specialist Holdout Evaluations

| Metric | Blur (29C-B) | Scratch (29D-D) | Missing / irregular (29E-D) |
|---|---:|---:|---:|
| Damaged evaluation cases | 108 | 108 | 144 |
| Correct specialist routing | 98.15% | 96.30% | 96.53% |
| Mean mask IoU | 95.35% | 99.31% | 97.63% |
| Mean inside-mask PSNR gain | +2.73 dB | +10.68 dB | +8.05 dB |
| Improved images | 102/108 | 103/108 | 134/144 |
| Clean outputs pixel-identical | 108/108 | 108/108 | 144/144 |
| Acceptance criteria | PASS | PASS | PASS |

The combined 360 clean-image count represents
evaluation instances, not necessarily unique
source images.

![Historical specialist holdout performance](docs/assets/specialist_holdout_performance.png)

*Figure: Mean end-to-end damaged-region PSNR gains
from the respective historical specialist holdouts.*

### Historical 29F-C1 Integration Evaluation

| Metric | Result |
|---|---:|
| Evaluation samples | 180 |
| Samples per image category | 30 |
| Successful executions | 180/180 |
| Exact classification accuracy | 93.33% |
| Operational routing accuracy | 98.89% |
| Preserve-route pixel-identical outputs | 31/31 |

The 29F evaluation used the earlier noise specialist.
Its detector, classifier and deblur checkpoints
match the current release, but its complete
pipeline and denoiser differ from 30B.

These are historical integration results, not
a new 180-image benchmark of the final 30B system.

### 30B Noise Specialist Training

| Epoch | Training loss | Validation loss | Validation PSNR |
|---|---:|---:|---:|
| 1 | 0.01963337 | 0.01761803 | 32.466095 |
| 2 | 0.01805656 | 0.01761896 | 32.657912 |
| **3** | **0.01799086** | **0.01745026** | **32.755489** |
| 4 | 0.01782422 | 0.01749227 | 32.738757 |

Epoch 3 achieved the highest validation PSNR
and lowest validation loss among the four epochs.

The upgraded checkpoint was subsequently exercised
through the integrated 30B pipeline.

![30B validation PSNR](docs/assets/30b_validation_psnr.png)

*Figure: Validation PSNR progression across four epochs.*

![30B training and validation loss](docs/assets/30b_training_loss.png)

*Figure: Recorded training and validation loss.
Epoch 3 was selected as the final checkpoint.*

### Evaluation Methodology

- Frozen model and pipeline fingerprints.
- Separate development and final holdout evaluation.
- Predefined acceptance criteria.
- Ground-truth and predicted-mask comparisons.
- Clean-image preservation checks.
- Specialist routing diagnostics.
- Recorded limitations and failed acceptance checks.

The historical results are transcribed from saved
experimental records. No new benchmark was run
for this documentation update.

Supporting records: [Experimental Evidence](docs/evidence/README.md).

## Limitations

The system performs strongest on damage patterns similar to its training and validation distributions.

Performance on completely unseen real-world images can be less consistent because of domain shift.

The 30B upgrade improved generalization for unseen noise, but the system should still be considered a research and portfolio prototype rather than a universal photo-restoration solution.

Damage-mask accuracy can also affect restoration quality because the specialists operate primarily on regions identified by the detector.


The 29A final internal test passed its acceptance
criteria, but the external synthetic evaluation
achieved 74% specialist routing accuracy on
50 damaged images.

This highlights sensitivity to unseen degradation
patterns, particularly scratch and missing-region
damage. The system should not be interpreted as
a universally reliable restoration solution.

The historical 29F integration benchmark has not
been repeated for the upgraded 30B configuration.

## Third-Party Components

This project uses:

- Restormer
- OpenCV
- PyTorch
- Pillow

See `THIRD_PARTY_NOTICES.md` for attribution information.

## Portfolio Summary

This project demonstrates:

- computer vision
- image restoration
- semantic damage classification
- image segmentation
- transformer-based restoration
- transfer learning and fine-tuning
- classical computer vision
- modular AI-system design
- GPU model training
- validation and failure analysis
- GUI development
- model integrity verification

## Individual Contributions

**Developer:** Mlandvo Welcome Nkambule

**Project type:** Individual academic engineering project

**Institution:** National Dong Hwa University, Taiwan

This project was independently developed as an
end-to-end computer vision and image restoration system.

### Engineering Contributions

- Designed the modular multi-specialist restoration architecture.
- Developed synthetic degradation generation and dataset preparation workflows.
- Trained and refined the U-Net-based damage detection model.
- Developed and trained a four-channel mask-aware ResNet18 classifier.
- Fine-tuned Restormer models for localized denoising and deblurring.
- Integrated Navier-Stokes and Telea inpainting specialists.
- Designed automatic damage detection and specialist routing mechanisms.
- Conducted controlled experiments, checkpoint selection and frozen holdout evaluations.
- Implemented the desktop restoration application and command-line workflow.
- Established SHA-256 artifact integrity verification.
- Packaged trained models, deployment resources and experimental documentation.

The project builds upon established research
architectures and third-party implementations.

See [Third-Party Notices](THIRD_PARTY_NOTICES.md)
for upstream attribution.

## Documentation and Attribution

| Resource | Description |
|---|---|
| [Experimental Evidence](docs/evidence/README.md) | Historical evaluation and training records |
| [Dataset Provenance](docs/DATASET_PROVENANCE.md) | Dataset sources and usage restrictions |
| [Third-Party Notices](THIRD_PARTY_NOTICES.md) | External software and research attribution |
| [Release Manifest](RELEASE_MANIFEST.txt) | Production artifact fingerprints |
