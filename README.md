# Deep representation-based phenotypes in lettuce

This repository provides the trained multitask Swin-T model, the image phenotype workflow, and the image-level phenotypes used in the lettuce study. The [Lettuce DRP Images dataset](https://huggingface.co/datasets/Crystalysafer/DRP_lettuce_images) hosts the segmented images and split metadata.

## 1. Test the released model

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
python -m drp verify-model
```

This check uses three included test images. It verifies the model artifacts against their SHA-256 digests and compares the extracted DRP and TIP values with the archived values. The released weights are in [models/lettuce_drp_swin_t.safetensors](models/lettuce_drp_swin_t.safetensors). The [model artifact manifest](models/model_artifacts.json) identifies the checkpoint, its configuration, the cultivar class map, and the PCA mean and loadings. Inference uses CPU by default. Use `--device cuda` with a compatible CUDA build of PyTorch and torchvision.

## 2. Extract image-level phenotypes

Use segmented single-plant images on a black background. The DRP command crops each plant using its minimum enclosing circle and resizes the crop to 224 × 224. Pass `--normalized` for inputs that have already undergone this preprocessing. The TIP command measures six conventional image traits from the segmented 1000 × 1000 inputs at their original scale.

```sh
python -m drp extract-drps --manifest examples/image_manifest.csv --image-root examples --out output/example_drps.csv
python -m drp extract-tips --manifest examples/image_manifest.csv --image-root examples --out output/example_tips.csv
```

Both commands also accept `--images path/to/plant.png`. For a collection, use a CSV with `cultivar`, `plant_id`, `date`, and `image_path` columns. Paths are relative to `--image-root`. One row identifies one image by cultivar, plant, and imaging date. The dates `3-15`, `3-20`, `3-25`, `3-30`, `4-4`, and `4-9` correspond to D19, D24, D29, D34, D39, and D44, respectively.

The model exports PC1–PC10 from its 256-dimensional cultivar projection using the saved study PCA mean and loadings. It also returns the predicted cultivar and imaging stage. The TIP output includes foreground area (pixels²), contour perimeter (pixels), solidity (foreground area divided by the convex hull area), circularity, mean green intensity, and the ratio of mean red to mean green intensity.

## 3. Download the study images and evaluate the held-out test split

The image collection contains 14,994 accepted segmented PNGs from D19 to D44. Filenames use stage labels, such as `BDWY_10_D19.png`. The plant-level split contains 11,217 training, 1,249 validation, and 2,528 test images. All images of a plant belong to the same split. The open dataset and the manifest in this repository use the same sample IDs and image paths.

```sh
python -m pip install huggingface_hub
hf download Crystalysafer/DRP_lettuce_images --repo-type dataset --local-dir data/lettuce_images
python -m drp extract-drps --manifest study/image_manifest.csv --image-root data/lettuce_images/images --split test --out output/test_drps.csv
python -m drp evaluate-model --input output/test_drps.csv --out output/test_classification_metrics.json
```

The evaluation reports cultivar and stage top-1 accuracy for held-out images. The classification metrics describe performance on held-out plants within the study cultivar panel. The archived phenotype tables below provide inputs for analyses of representation quality and temporal stability.

## 4. Reuse the archived study phenotypes

| File | Contents |
| --- | --- |
| `study/image_manifest.csv` | Cultivar, plant ID, imaging date, stage, split, and paths for the 14,994 images on Hugging Face. |
| `study/image_level_drps.csv` | Archived image-level PC1–PC10 used in the study analyses. |
| `study/image_level_tips.csv` | Six TIPs calculated on the segmented 1000 × 1000 images. |

Use the archived tables for analyses based on the reported phenotype values. The aggregation command averages dates within each plant and then gives each plant equal weight in the cultivar mean. It writes the pooled table and a table for each available stage.

```sh
python -m drp aggregate-phenotypes --input study/image_level_drps.csv --out-dir output/cultivar_drps
python -m drp aggregate-phenotypes --input study/image_level_tips.csv --out-dir output/cultivar_tips
```

Each command expects a new output file or directory.

## 5. Run GWAS with a genotype panel

Install GEMMA and PLINK 1.9 and supply a quality-controlled PLINK binary panel (`.bed`, `.bim`, and `.fam`). The FAM IID must match the cultivar identifier in the phenotype table. Reproducing the study GWAS requires the corresponding cultivar cohort and SNP set as additional inputs. The study used 141 genotyped cultivars overall and 136 at D44.

```sh
python -m drp run-gwas --input output/cultivar_drps/all.csv --trait PC1 --bfile path/to/genotypes --out-dir output/gwas_pc1
```

This command matches phenotype rows to FAM order, calculates the centered relatedness matrix with GEMMA, runs a univariate linear mixed model, and reports Wald P values. The output includes the association table and the suggestive and Bonferroni thresholds based on the number of tested SNPs. Use the stage-specific aggregate tables for stage-specific analyses.

## 6. Train a model with the study objectives

The trainer jointly optimizes the shared backbone and the cultivar and imaging-stage branches. It takes an image manifest with a `split` column containing `train`, `val`, or `test`. Random crop, rotation, and horizontal flip are applied during training. The imaging-stage loss weight is 0.5 and the cross-correlation penalty weight is 0.001. Training saves the checkpoint with the highest validation cultivar accuracy and its cultivar class map.

```sh
python -m drp train-model --manifest study/image_manifest.csv --image-root data/lettuce_images/images --out-dir runs/swin_t
```

To extract DRPs from a newly trained model, select the training split and fit a matching PCA basis. Reuse that basis on the held-out split and subsequent image collections.

```sh
python -m drp extract-drps --manifest study/image_manifest.csv --image-root data/lettuce_images/images --split train --weights runs/swin_t/best.safetensors --classes runs/swin_t/cultivars.csv --fit-pca runs/swin_t/pca.npz --out output/fitted_train_drps.csv
python -m drp extract-drps --manifest study/image_manifest.csv --image-root data/lettuce_images/images --split test --weights runs/swin_t/best.safetensors --classes runs/swin_t/cultivars.csv --pca runs/swin_t/pca.npz --out output/fitted_test_drps.csv
```
