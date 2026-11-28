"""Entry points for prediction, TIP measurement, aggregation, and GWAS."""

import argparse
from pathlib import Path

import numpy as np

from .images import KEY, STAGES, TRAITS, compute_tips, input_image, manifest_rows, read_csv, read_rgb, write_csv


ROOT = Path(__file__).resolve().parent.parent
PCS = tuple(f"PC{i}" for i in range(1, 11))


def inputs(args):
    if args.manifest:
        return manifest_rows(args.manifest, args.image_root)
    return [{"image_path": str(path), "file": path} for path in args.images]


def base_row(row):
    return {name: value for name, value in row.items() if name != "file"}


def predict(args):
    import torch
    from safetensors.torch import load_file
    from .images import normalize_tensor
    from .model import LettuceMTL

    rows = inputs(args)
    cultivars = read_csv(args.classes)
    if [int(row["class_id"]) for row in cultivars] != list(range(len(cultivars))):
        raise ValueError("Cultivar class IDs must be sequential and start at zero")
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = LettuceMTL(cultivars=len(cultivars))
    model.load_state_dict(load_file(str(args.weights)), strict=True)
    model.eval().to(args.device)
    if args.fit_pca and (args.pca or not args.manifest or len(rows) < 11 or any(row.get("split") != "train" for row in rows)):
        raise ValueError("PCA fitting requires a train-only manifest with at least 11 images and no --pca")
    if args.pca is None and not args.fit_pca and args.weights != ROOT / "models/lettuce_swin_t_mtl.safetensors":
        raise ValueError("Supply --pca paired with your weights or fit PCA on a train-only manifest")
    transform = normalize_tensor()
    output, features_by_batch = [], []
    with torch.inference_mode():
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset + args.batch_size]
            images = torch.stack([transform(input_image(row["file"], args.normalized)) for row in batch])
            features, _, logits, date_logits = model(images.to(args.device))
            features_by_batch.append(features.cpu().numpy())
            cultivar_ids = logits.argmax(dim=1).cpu().tolist()
            date_ids = date_logits.argmax(dim=1).cpu().tolist()
            for row, cultivar_id, date_id in zip(batch, cultivar_ids, date_ids):
                output.append({**base_row(row), "predicted_cultivar": cultivars[cultivar_id]["cultivar"],
                               "predicted_stage": tuple(STAGES.values())[date_id]})
    features = np.concatenate(features_by_batch).astype(np.float64)
    if args.fit_pca:
        mean = features.mean(axis=0)
        _, _, vectors = np.linalg.svd(features - mean, full_matrices=False)
        loadings = vectors[:10]
        pivots = np.argmax(np.abs(loadings), axis=1)
        loadings *= np.sign(loadings[np.arange(10), pivots])[:, None]
        args.fit_pca.parent.mkdir(parents=True, exist_ok=True)
        with args.fit_pca.open("xb") as handle:
            np.savez(handle, mean=mean, loadings=loadings)
    else:
        with np.load(args.pca or ROOT / "models/study_pca.npz", allow_pickle=False) as pca:
            mean, loadings = pca["mean"], pca["loadings"]
    if mean.shape != (256,) or loadings.shape != (10, 256):
        raise ValueError("Expected a 256-feature mean and 10 × 256 PCA loadings")
    for row, scores in zip(output, (features - mean) @ loadings.T):
        row.update(zip(PCS, scores))
    write_csv(args.out, output)


def measure_tips(args):
    output = []
    for row in inputs(args):
        try:
            traits = compute_tips(read_rgb(row["file"]))
        except ValueError as error:
            raise ValueError(f"{row['file']}: {error}") from error
        output.append({**base_row(row), **traits})
    write_csv(args.out, output)


def aggregate(args):
    import pandas as pd

    source = pd.read_csv(args.input, dtype={field: str for field in KEY})
    columns = [field for field in PCS + TRAITS if field in source]
    if not columns or source.empty or source[list(KEY)].isna().any().any() or source.duplicated(list(KEY)).any():
        raise ValueError("Expected numeric phenotypes and unique cultivar, plant_id, date rows")
    if not source.date.isin(STAGES).all():
        raise ValueError(f"Date must be one of {', '.join(STAGES)}")
    source[columns] = source[columns].apply(pd.to_numeric)
    if not np.isfinite(source[columns].to_numpy()).all():
        raise ValueError("Phenotype columns contain non-finite values")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    plant = source.groupby(["cultivar", "plant_id"], sort=True)[columns].mean()
    overall = plant.groupby("cultivar")[columns].mean()
    overall.to_csv(args.out_dir / "all.csv")
    for date, rows in source.groupby("date"):
        rows.groupby("cultivar", sort=True)[columns].mean().to_csv(args.out_dir / f"{STAGES[date]}.csv")


def add_images(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--images", nargs="+", type=Path)
    group.add_argument("--manifest", type=Path)
    parser.add_argument("--image-root", default=Path("."), type=Path)
    parser.add_argument("--out", required=True, type=Path)


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def main():
    from .gwas import add_gwas_command
    from .train import add_train_command

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    inference = commands.add_parser("predict", help="Export cultivar predictions and PC1–PC10")
    add_images(inference)
    inference.add_argument("--normalized", action="store_true", help="Input is already normalized to 224 × 224")
    inference.add_argument("--weights", type=Path, default=ROOT / "models/lettuce_swin_t_mtl.safetensors")
    inference.add_argument("--classes", type=Path, default=ROOT / "models/cultivars.csv")
    inference.add_argument("--pca", type=Path)
    inference.add_argument("--fit-pca", type=Path, help="Fit and save PCA using only the supplied training images")
    inference.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    inference.add_argument("--batch-size", default=16, type=positive_int)
    inference.add_argument("--threads", default=2, type=positive_int)
    inference.set_defaults(function=predict)
    tips = commands.add_parser("tips", help="Measure six TIPs from segmented 1000 × 1000 images")
    add_images(tips)
    tips.set_defaults(function=measure_tips)
    reduction = commands.add_parser("aggregate", help="Build pooled and per-date cultivar phenotype tables")
    reduction.add_argument("--input", required=True, type=Path)
    reduction.add_argument("--out-dir", required=True, type=Path)
    reduction.set_defaults(function=aggregate)
    add_gwas_command(commands)
    add_train_command(commands, positive_int)
    args = parser.parse_args()
    try:
        args.function(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
