"""Train the study's cultivar and imaging-date classifier."""

from pathlib import Path

from .images import STAGES, manifest_rows, write_csv


def train(args):
    import random

    import numpy as np
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    from .model import LettuceMTL, cross_correlation_loss

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    if args.batch_size < 2 or args.workers < 0 or args.seed < 0:
        raise ValueError("Training needs a batch size of at least two and nonnegative workers and seed")
    rows = manifest_rows(args.manifest, args.image_root)
    plant_splits = {}
    for row in rows:
        split = row.get("split")
        if row["date"] not in STAGES or split not in {"train", "val", "test"}:
            raise ValueError("Each row needs a study date and a train, val, or test split")
        plant = (row["cultivar"], row["plant_id"])
        if plant_splits.setdefault(plant, split) != split:
            raise ValueError(f"Plant {plant} occurs in multiple splits")

    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    classes = {name: i for i, name in enumerate(sorted({row["cultivar"] for row in train_rows}))}
    if len(train_rows) < 2 or not val_rows or any(row["cultivar"] not in classes for row in val_rows):
        raise ValueError("Need at least two training images and validation images with known cultivars")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    use_amp = args.device == "cuda"
    sampler_seed = torch.Generator().manual_seed(args.seed)
    train_data = Images(train_rows, classes, args.normalized, augment=True)
    val_data = Images(val_rows, classes, args.normalized, augment=False)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_amp)
    train_loader = DataLoader(train_data, shuffle=True, generator=sampler_seed,
                              drop_last=len(train_rows) % args.batch_size == 1, **loader_args)
    val_loader = DataLoader(val_data, **loader_args)
    model = LettuceMTL(cultivars=len(classes), imagenet=not args.scratch).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.out_dir / "cultivars.csv",
              [{"class_id": index, "cultivar": name} for name, index in classes.items()])
    best_acc, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            x, cultivar, date = (part.to(args.device) for part in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=use_amp):
                f_c, f_t, cultivar_logits, date_logits = model(x)
                loss = F.cross_entropy(cultivar_logits, cultivar) + 0.5 * F.cross_entropy(date_logits, date)
            loss = loss + 0.001 * cross_correlation_loss(f_c, f_t)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        model.eval()
        correct = 0
        with torch.inference_mode():
            for x, cultivar, _ in val_loader:
                _, _, logits, _ = model(x.to(args.device))
                correct += int((logits.argmax(dim=1).cpu() == cultivar).sum())
        val_acc = correct / len(val_data)
        history.append({"epoch": epoch, "validation_cultivar_accuracy": val_acc})
        print(f"Epoch {epoch}: validation cultivar accuracy {val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            weights = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
            temporary = args.out_dir / "best.tmp"
            save_file(weights, str(temporary))
            temporary.replace(args.out_dir / "best.safetensors")
    write_csv(args.out_dir / "history.csv", history)


class Images:
    def __init__(self, rows, classes, normalized, *, augment):
        from torchvision import transforms as T

        from .images import normalize_tensor

        self.rows = rows
        self.classes = classes
        self.normalized = normalized
        self.dates = {date: index for index, date in enumerate(STAGES)}
        steps = []
        if augment:
            steps = [
                T.RandomResizedCrop(224, scale=(0.85 ** 2, 1.15 ** 2), ratio=(1.0, 1.0), antialias=True),
                T.RandomRotation(45, interpolation=T.InterpolationMode.BILINEAR, fill=0),
                T.RandomHorizontalFlip(),
            ]
        self.transform = T.Compose([*steps, normalize_tensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from .images import input_image

        row = self.rows[index]
        return self.transform(input_image(row["file"], self.normalized)), self.classes[row["cultivar"]], self.dates[row["date"]]


def add_train_command(commands, positive_int):
    parser = commands.add_parser("train-model", aliases=["train"], help="Train a Swin-T model with the study objectives")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--scratch", action="store_true", help="Disable ImageNet initialization")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", default=500, type=positive_int)
    parser.add_argument("--batch-size", default=64, type=positive_int)
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--threads", default=2, type=positive_int)
    parser.add_argument("--seed", default=42, type=int)
    parser.set_defaults(function=train)
