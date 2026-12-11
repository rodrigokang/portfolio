# Skin Lesion Triage

This directory contains the implementation of **Skin Lesion Triage**, part of the portfolio [Data Science Across Domains](https://rodrigokang.github.io/portfolio).

The project investigates the use of deep learning for computer-assisted skin lesion triage using dermoscopic images. A convolutional neural network (CNN) trained from scratch is compared with a pretrained ResNet-18 adapted through transfer learning. The objective is to assess image-based lesion prioritisation rather than automated diagnosis.

The experimental workflow includes lesion-aware dataset partitioning, training-only estimation of normalisation statistics, data augmentation, class-weighted optimisation, model selection based on validation average precision (AP), and operating-threshold selection by maximising the F2 score on the validation set. The selected model is evaluated on a held-out test set, with lesion-aware bootstrap confidence intervals, subgroup analysis, and Grad-CAM visualisations.

## Repository Structure

```text
skin-lesion-triage/
├── README.md
├── requirements.txt
├── skin-lesion-triage.ipynb
├── skin-lesion-triage.html
├── data/
│   ├── ISIC-images.zip
│   └── challenge-2018-task-3-training_metadata_2026-12-10.csv
└── output/
    ├── figures/
    ├── tables/
    ├── baseline-cnn.pt
    ├── resnet18-head.pt
    └── resnet18-fine-tuned.pt
```

The notebook contains the complete experimental workflow. The HTML version is intended for viewing the executed notebook without running the code. The `output/` directory is generated during execution and contains figures (PNG), tables and predictions (CSV), and model checkpoints (PT).

## Dataset

The implementation uses 10,015 dermoscopic images from the HAM10000 dataset, distributed through the [ISIC 2018 Challenge – Task 3 Training Collection](https://api.isic-archive.com/collections/66/).

Download the images and metadata from the collection and place them in the `data/` directory using the filenames shown above. The notebook reads the images directly from the ZIP archive, so extraction is not required. The dataset is not included in this repository.

The seven original diagnostic categories are grouped into two classes: priority review (`mel`, `bcc`, and `akiec`) and lower-priority review (`nv`, `bkl`, `df`, and `vasc`). This binary target is defined for experimental purposes and does not represent a clinically validated referral protocol.

## Environment and Execution

The implementation was developed using Python 3.13. From the `skin-lesion-triage/` directory, create and configure a dedicated Conda environment:

```bash
conda create -n skin-lesion-triage python=3.13
conda activate skin-lesion-triage
python -m pip install -r requirements.txt
python -m ipykernel install --user --name skin-lesion-triage --display-name "Python (Skin Lesion Triage)"
```

Launch JupyterLab:

```bash
jupyter lab
```

Open `skin-lesion-triage.ipynb`, select the `Python (Skin Lesion Triage)` kernel, and run the cells sequentially. The notebook creates the output directories automatically. Model training is performed during execution, and existing output files may be overwritten.

The initial loading of ResNet-18 may require an internet connection to download the pretrained ImageNet weights. The notebook uses CUDA when available in the installed PyTorch build and otherwise runs on the CPU.

Random seeds are set to support reproducibility, although numerical results may vary across software versions and hardware configurations. The reported experiments used Python 3.13.5 and PyTorch 2.13.0+cpu.

## Copyright

Copyright © Rodrigo Kang.

All rights reserved. The dataset remains subject to its original terms of use.

