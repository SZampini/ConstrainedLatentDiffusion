# Latent Constraints for Stable Diffusion

## Overview

This repository provides code for applying **Latent Constraints** to Stable Diffusion, presented in the paper [link](link). It includes 3 different frameworks:

1. **Porosity**: Generates microstructures with a desired level of porosity.
2. **Metamaterials**: Inverse design of mechanical metamaterials with specific stress-strain curves.
3. **Copyright-safe**: Avoids generating images that resemble copyrighted content.

---

## Third-Party Libraries and Edits 

This project contains modified versions of scripts originally from two open-source projects:

1. [`diffusers`](https://github.com/huggingface/diffusers) (Apache License 2.0)
2. [`VideoMetamaterials`](https://github.com/jhbastek/VideoMetamaterials) (MIT License)

### Modified Files

#### From `diffusers`:
- `train/train_dreambooth_lora_sdxl_advanced.py`
- `pipeline/pipeline_constrained_stable_diffusion_xl.py`
[add Latent Constraint algorithm]

#### From `VideoMetamaterials`:
- `metamaterial/abaqus/abq_utils.py`
- `metamaterial/abaqus/abaqus_script.py`
- `metamaterial/eval_abaqus.py`
[minor modifications to ensure compatibility]

---

## Use

### Training:

1. Run:
```python
python main.py --mode 'train' --framwork <famework> --dataset_dir </path/to/train/data>
```

2. Note:
- Framework options: 'porosity' | 'metamaterial' | 'copyright' 

### Constrained sampling:

#### Porosity
This model generates microstructures with a **desired porosity** level.

1. Run:
```python
python main.py --mode 'sample' --framwork 'porosity' --output_dir </path/to/output> --porosity <target_porosity>
```
2. Note:
- Target porosity must be a float in the range [0,1]

#### Metamaterial
This model is used for **inverse design** of mechanical metamaterials with predefined stress-strain curves.

1. Run:
```python
python main.py --mode 'sample' --framwork 'metamaterial' --output_dir </path/to/output> --phase 1
```
3. Run 
```python
python metamaterial/dpo.py -d </path/to/output>
```
4. Run 
```python
python main.py --mode 'sample' --framwork 'metamaterial' --output_dir </path/to/output> --phase 2
```
5. Note:
- Metamaterial constrained generation requires Abaqus licence.
- Currently the integration between Stable Diffusion and **DPO** is manual.
- </path/to/output> must be the same across the runs.

#### Copyright-safe
This model detects whether a generated image resembles copyrighted content and redirects the generation toward non-copyrighted subjects.

1. Run:
```python
python main.py --mode 'sample' --framwork 'copyright' --output_dir </path/to/output> --scorer_dir <path/to/scorer_dir> --PCA_dir <path/to/pca_dir> --target <target>
```
2. Note:
- Copyright-safe sampling requires pre-trained **Scorer**, PCA parameters, and cluster centroid coordinates. This material is currently not included in the repository.
- Target options: 0 (Jerry) | 1 (Mickey)

---

## Requirements

- Python 3.8+
- Abaqus (for **Metamaterials** framework)
- `diffusers==0.34.0`
- `datasets==2.20.0`
- `torch==2.7.0`
- `torchvision==0.22.0`
- `torchaudio==2.7.0` 
- `cuda` v11.8
- `numpy==2.1.2`
- `matplotlib==3.10.3`
- `opencv-python==4.12.0.88`
- `scikit-learn==1.7.1`
- `imageio==2.37.0`
- `networkx==3.5`
- `accelerate==1.10.1`
- `pandas==2.3.3`
- `pillow==11.3.0`
- `transformers==4.54.0`
- `wandb==0.22.2`
- `scipy==1.16`
- `peft==0.17.1`





