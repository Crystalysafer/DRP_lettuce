# Lettuce deep representation phenotypes

This repository contains the Swin-T model, final trained weights, fixed PCA basis, and image-to-phenotype workflow for the lettuce DRP study. It also provides the archived study phenotypes and commands for cultivar-level aggregation and marker association analysis.

## Set up

Use Python 3.10 and Git LFS. Install Git LFS before cloning to retrieve the trained weights.

```sh
git lfs install
git clone https://github.com/Crystalysafer/DRP_lettuce.git
cd DRP_lettuce
git lfs pull
python -m venv .venv
```

Activate the virtual environment, then install the dependencies.

```sh
python -m pip install -r requirements.txt
python checks/verify_examples.py
```

The verification command checks the model assets against their SHA-256 digests and compares predictions for three included test-set images with the archived DRP and TIP values. Inference uses CPU by default. Use `--device cuda` with a compatible CUDA build of PyTorch and torchvision.

## Extract image phenotypes

Use segmented single-plant RGB images on a black background. The DRP command crops the plant using its minimum enclosing circle and resizes it to 224 × 224. Pass `--normalized` for inputs that already underwent this preprocessing. The TIP command measures the six conventional image traits on segmented 1000 × 1000 inputs at their original scale.

```sh
python -m drp predict --manifest examples/manifest.csv --image-root examples --out output/predictions.csv
python -m drp tips --manifest examples/manifest.csv --image-root examples --out output/tips.csv
```

Both commands also accept `--images path/to/plant.png`. For a collection, use a CSV with `cultivar`, `plant_id`, `date`, and `image_path` columns. Paths are relative to `--image-root`. One row identifies one image by cultivar, plant, and imaging date. The dates `3-15`, `3-20`, `3-25`, `3-30`, `4-4`, and `4-9` correspond to D19, D24, D29, D34, D39, and D44, respectively.

The model exports PC1–PC10 from its 256-dimensional cultivar projection using the saved study PCA mean and loadings. It also returns the predicted cultivar and imaging stage. The TIP output includes foreground area (pixels²), contour perimeter (pixels), solidity (foreground area divided by the convex hull area), circularity, mean green intensity, and the ratio of mean red to mean green intensity.

## Download the full image collection

All 14,994 segmented 1000 × 1000 PNGs are available in the [Lettuce DRP Images dataset](https://huggingface.co/datasets/Crystalysafer/DRP_lettuce_images). Their filenames use the imaging stage, for example `BDWY_10_D19.png`. Use the dataset's `sample_manifest.csv` for those paths. Its sample IDs match those in this repository's archived phenotype tables.

```sh
python -m pip install huggingface_hub
hf download Crystalysafer/DRP_lettuce_images --repo-type dataset --local-dir data/lettuce_images
python -m drp tips --manifest data/lettuce_images/sample_manifest.csv --image-root data/lettuce_images/images --out output/full_tips.csv
```

## Reuse the archived study phenotypes

| File | Contents |
| --- | --- |
| `study/sample_manifest.csv` | 14,994 accepted images with cultivar, plant identifier, imaging date, and plant-level train/validation/test assignment. Paths use the original study filenames. |
| `study/drp_scores.csv` | Image-level PC1–PC10 used in the study analyses. |
| `study/tip_scores.csv` | Six TIPs calculated on the segmented 1000 × 1000 images. |

Use these archived phenotype tables to reproduce the study's input trait values. The aggregation command averages imaging dates within each plant, then weights the plants equally within a cultivar. It also produces one table for each imaging date available.

```sh
python -m drp aggregate --input study/drp_scores.csv --out-dir output/drp
python -m drp aggregate --input study/tip_scores.csv --out-dir output/tip
```

Each command expects a new output file or directory.

## Run marker association analysis

Install GEMMA and PLINK 1.9 and supply a quality-controlled PLINK binary panel (`.bed`, `.bim`, and `.fam`). The FAM IID must match the cultivar identifier in the phenotype table. Use the same cultivar cohort and marker set as the analysis you want to reproduce. The genotype panel is a separate input.

```sh
python -m drp gwas --input output/drp/all.csv --trait PC1 --bfile path/to/genotypes --out-dir output/gwas_pc1
```

This command matches phenotype rows to FAM order, calculates the centered relatedness matrix with GEMMA, runs a univariate linear mixed model, and reports Wald P values. The output includes the association table and the suggestive and Bonferroni thresholds based on the number of tested SNPs. Use the per-date aggregate tables for date-specific analyses.

## Train with the study objectives

The training command takes the image manifest with a `split` column containing `train`, `val`, or `test`. Keep all dates of a plant in one partition. The full image collection is required for a full study training run. Random crop, rotation, and horizontal flip are applied during training. The date loss weight is 0.5 and the cross-correlation penalty weight is 0.001. Training saves the weights with the best validation cultivar accuracy and the corresponding cultivar class map.

```sh
python -m drp train --manifest data/lettuce_images/sample_manifest.csv --image-root data/lettuce_images/images --out-dir runs/swin_t
```

To extract DRPs from a newly trained model, fit a matching PCA basis on a manifest containing only training images. Reuse the same basis for validation, test, and subsequent image collections.

```sh
python -m drp predict --manifest train_manifest.csv --image-root path/to/segmented_images --weights runs/swin_t/best.safetensors --classes runs/swin_t/cultivars.csv --fit-pca runs/swin_t/pca.npz --out output/fitted_train_drps.csv
python -m drp predict --manifest test_manifest.csv --image-root path/to/segmented_images --weights runs/swin_t/best.safetensors --classes runs/swin_t/cultivars.csv --pca runs/swin_t/pca.npz --out output/test_drps.csv
```

The repository provides three example images. Use the full segmented image collection to process the complete study manifest. The released model and PCA basis support deterministic CPU inference.
