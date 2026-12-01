"""Reproduce the study's cultivar-level genomic BLUP."""

import time
from pathlib import Path

import numpy as np

from .gwas_workflow import STUDY, add_genotype_dir_argument, prepare_genotypes, read_study_panel
from .images import KEY, STAGES, TRAITS as TIPS
from .phenotypes import PCS


TRAITS = list(PCS + TIPS)
REPEATS = 20
FOLDS = 5
H_MAX = 1 - 1e-6
GRID = np.r_[np.arange(10) / 10, 1 - 10.0 ** -np.arange(2, 7)]
BED_LOOKUP = np.array([0, -1, 1, 2], dtype=np.int8)
BLOCK = 65536


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(raw, keep):
    return BED_LOOKUP[(raw[:, keep // 4] >> (2 * (keep % 4)).astype(np.uint8)) & 3]


def make_block(g):
    observed = g >= 0
    values = np.maximum(g, 0)
    return (values, observed, values.sum(axis=1, dtype=np.int16),
            observed.sum(axis=1, dtype=np.int16))


def load_blocks(path, n_fam, n_snps, keep):
    stride = (n_fam + 3) // 4
    require(path.stat().st_size == 3 + stride * n_snps, "BED byte length mismatch")
    with path.open("rb") as stream:
        require(stream.read(3) == b"\x6c\x1b\x01", "Expected SNP-major PLINK BED")
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=3, shape=(n_snps, stride))
    return [make_block(decode(raw[i:i + BLOCK], keep)) for i in range(0, n_snps, BLOCK)]


def kernel(blocks, test, n):
    from scipy.linalg.blas import ssyrk

    out = np.zeros((n, n), dtype=np.float64)
    denom, polymorphic = 0.0, 0
    for values, observed, total, count in blocks:
        train_sum = total - values[:, test].sum(axis=1, dtype=np.int16)
        train_n = count - observed[:, test].sum(axis=1, dtype=np.int16)
        # Training-monomorphic (including all missing) markers supply no information.
        use = (train_sum > 0) & (train_sum < 2 * train_n)
        if not use.any():
            continue
        means = train_sum[use] / train_n[use]
        denom += np.sum(means * (1 - means / 2), dtype=np.float64)
        polymorphic += int(use.sum())
        z = (values[use] - means[:, None].astype(np.float32)) * observed[use]
        out += ssyrk(1.0, np.ascontiguousarray(z).T, lower=1)
    require(denom > 0, "No informative markers in training fold")
    return (out + np.tril(out, -1).T) / denom, polymorphic, float(denom)


def fit_predict(k, train, test, y):
    from scipy.linalg import helmert
    from scipy.optimize import minimize_scalar

    a, v = k[np.ix_(train, train)], k[np.ix_(test, train)]
    q = helmert(len(train), full=False).T
    eig, rotation = np.linalg.eigh(q.T @ a @ q)
    require(eig.min() >= -1e-5, "Non-PSD training contrast kernel")
    eig = np.maximum(eig, 0)
    transform = q @ rotation
    scores = transform.T @ y
    n_contrast = len(train) - 1
    predicted = np.empty((len(test), y.shape[1]))
    diagnostics = []
    for j, z in enumerate(scores.T):
        def objective(h):
            d = 1 + h * (eig - 1)
            return float(np.log(d).sum() + n_contrast * np.log(np.sum(z ** 2 / d) / n_contrast))

        scan = np.array([objective(h) for h in GRID])
        best = int(np.argmin(scan))
        candidates = [(scan[best], GRID[best])]
        for i in range(len(GRID)):
            l, r = max(0, i - 1), min(len(GRID) - 1, i + 1)
            if scan[i] <= min(scan[l], scan[r]):
                opt = minimize_scalar(objective, bounds=(GRID[l], GRID[r]),
                                      method="bounded", options={"xatol": 1e-10})
                require(opt.success, "REML optimization failed")
                candidates.append((opt.fun, opt.x))
        _, h = min(candidates)
        h = float(np.clip(h, 0, H_MAX))
        d = 1 + h * (eig - 1)
        b = transform @ (z / d)
        mu = float(np.mean(y[:, j] - h * a @ b))
        predicted[:, j] = mu + h * v @ b
        diagnostics.append((h, float(np.sum(z ** 2 / d) / n_contrast),
                            "zero" if h <= 1e-7 else "upper" if h >= H_MAX - 1e-7 else "interior"))
    require(np.isfinite(predicted).all(), "Non-finite predictions")
    return predicted, diagnostics


def self_check():
    # Check SNP-major bit ordering, missing-value imputation and test-only polymorphism.
    raw = np.array([[0b11100100, 0b00000010]], dtype=np.uint8)
    np.testing.assert_array_equal(decode(raw, np.arange(5)), [[0, -1, 1, 2, 1]])
    g = np.array([[0, 1, -1, 2], [0, 0, 0, 2], [-1, 2, 1, 0], [1, 2, 2, -1]])
    train, test = np.arange(3), np.array([3])
    dense = np.where(g < 0, np.nan, g)
    m = np.nanmean(dense[:, train], axis=1)
    z = np.nan_to_num(dense - m[:, None])
    z[(m == 0) | (m == 2)] = 0
    expected_denom = np.sum(m * (1 - m / 2))
    k, n, denom = kernel([make_block(g)], test, 4)
    require(n == 3, "Unexpected count in toy kernel")
    np.testing.assert_allclose(denom, expected_denom)
    np.testing.assert_allclose(k, z.T @ z / expected_denom, atol=2e-7)

    # Compare the contrast-space predictor with direct GLS/BLUP at fitted h.
    rng = np.random.default_rng(2049)
    x = rng.normal(size=(18, 5))
    x -= x[:14].mean(axis=0)
    k = x @ x.T / x.shape[1]
    train, test = np.arange(14), np.arange(14, 18)
    y = (3 + x[:14] @ rng.normal(size=5) + rng.normal(size=14) * .2)[:, None]
    estimates, diagnostics = fit_predict(k, train, test, y)
    h = diagnostics[0][0]
    require(0 < h < H_MAX, "Toy model did not exercise interior solution")
    vc = (1 - h) * np.eye(len(train)) + h * k[np.ix_(train, train)]
    ones = np.ones(len(train))
    mu = (ones @ np.linalg.solve(vc, y[:, 0])) / (ones @ np.linalg.solve(vc, ones))
    reference = mu + h * k[np.ix_(test, train)] @ np.linalg.solve(vc, y[:, 0] - mu)
    np.testing.assert_allclose(estimates[:, 0], reference, atol=1e-9)


def metrics(frame):
    observed = frame.observed.to_numpy()
    predicted = frame.predicted.to_numpy()
    rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
    baseline = float(np.sqrt(np.mean((observed - frame.training_mean.to_numpy()) ** 2)))
    constant = np.ptp(predicted) <= 1e-12 * max(1.0, np.abs(predicted).max())
    r = np.nan if constant else float(np.corrcoef(observed, predicted)[0, 1])
    return dict(n_materials=len(frame), pearson_r=r, rmse=rmse,
                baseline_rmse=baseline, relative_rmse=rmse / baseline,
                rmse_improvement_pct=100 * (1 - rmse / baseline))


def phenotype_panel(cultivars):
    import pandas as pd

    key = list(KEY)
    drps = pd.read_csv(STUDY / "image_level_drps.csv", usecols=key + list(PCS), dtype={name: str for name in key})
    tips = pd.read_csv(STUDY / "image_level_tips.csv", usecols=key + list(TIPS), dtype={name: str for name in key})
    paired = drps.merge(tips, on=key, how="outer", validate="one_to_one", indicator=True)
    require(len(paired) == 14994 and paired["_merge"].eq("both").all(),
            "Expected 14,994 matching rows in the archived DRP and TIP tables")
    require(not paired[key].isna().any().any() and set(paired.date) == set(STAGES),
            "Missing or unexpected image keys in the archived tables")
    require(np.isfinite(paired[TRAITS].to_numpy()).all(), "Non-finite archived phenotype values")

    plants = paired.groupby(key[:2])[TRAITS].mean()
    panel = plants.groupby(level="cultivar").mean().reindex(cultivars)
    panel.index.name = "GWAS_ID"
    require(np.isfinite(panel.to_numpy()).all(), "The archive does not cover all genotyped cultivars")
    panel.insert(0, "n_images", paired.groupby("cultivar").size().reindex(cultivars))
    panel.insert(0, "n_plants", plants.groupby(level="cultivar").size().reindex(cultivars))
    return panel


def read_folds(cultivars):
    import pandas as pd

    folds = pd.read_csv(STUDY / "gblup_fold_assignments.csv",
                        dtype={"repeat": int, "GWAS_ID": str, "fold": int})
    require(len(folds) == REPEATS * len(cultivars) and set(folds.GWAS_ID) == set(cultivars)
            and set(folds["repeat"]) == set(range(1, REPEATS + 1)),
            "The fixed GBLUP folds do not match the study cultivar panel")
    assignments = folds.pivot(index="repeat", columns="GWAS_ID", values="fold").loc[:, cultivars]
    required_labels = set(range(1, FOLDS + 1))
    require(all(set(row) == required_labels for row in assignments.to_numpy()),
            "Each GBLUP repeat must assign every cultivar to one of the five folds")
    return folds, assignments.to_numpy(dtype=int)


def run_study_gblup(args):
    self_check()
    print("Synthetic BED, genomic relationship matrix and GLS/BLUP checks passed.", flush=True)
    if args.self_check:
        return

    import pandas as pd

    source = args.genotype_dir.resolve()
    manifest, names = read_study_panel(source)
    cultivars = names["full141"]
    panel = phenotype_panel(cultivars)
    folds, assignments = read_folds(cultivars)
    n, n_snps = len(panel), manifest["snps"]
    values = panel[TRAITS].to_numpy()
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    prefix = prepare_genotypes(source, output / "genotypes", manifest, names, args.plink,
                               include_d44=False)["full141"]
    panel.to_csv(output / "cultivar_phenotypes.csv")
    folds.to_csv(output / "fold_assignments.csv", index=False)

    started = time.monotonic()
    blocks = load_blocks(prefix.with_suffix(".bed"), n, n_snps, np.arange(n))
    print(f"Panel: {n} cultivars, {n_snps:,} QC SNPs, {len(TRAITS)} traits.", flush=True)
    predictions = []
    fits = []
    for repeat, assignment in enumerate(assignments, 1):
        for fold in range(1, FOLDS + 1):
            train = np.flatnonzero(assignment != fold)
            test = np.flatnonzero(assignment == fold)
            relationship, markers, denominator = kernel(blocks, test, n)
            require(np.max(np.abs(relationship[np.ix_(train, train)].mean(axis=0))) < 1e-6,
                    "Training relationship matrix is not column-centered")
            predicted, diagnostics = fit_predict(relationship, train, test, values[train])
            baseline = values[train].mean(axis=0)
            for j, trait in enumerate(TRAITS):
                predictions.extend((repeat, fold, cultivars[t], trait, values[t, j],
                                    predicted[b, j], baseline[j]) for b, t in enumerate(test))
                fits.append((repeat, fold, trait, len(train), len(test), markers, denominator,
                             *diagnostics[j]))
        print(f"Completed repeat {repeat}/{REPEATS} ({time.monotonic() - started:.1f}s).", flush=True)

    predictions = pd.DataFrame(predictions, columns=[
        "repeat", "fold", "GWAS_ID", "trait", "observed", "predicted", "training_mean"])
    require(len(predictions) == REPEATS * n * len(TRAITS)
            and not predictions.duplicated(["repeat", "GWAS_ID", "trait"]).any(),
            "Unexpected out-of-fold prediction coverage")
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    pd.DataFrame(fits, columns=[
        "repeat", "fold", "trait", "n_train", "n_test", "n_polymorphic_train",
        "grm_denominator", "kernel_mixing", "reml_scale", "boundary"
    ]).to_csv(output / "fold_model_fits.csv", index=False)

    per_repeat = pd.DataFrame([
        {"repeat": repeat, "trait": trait, **metrics(rows)}
        for (repeat, trait), rows in predictions.groupby(["repeat", "trait"])
    ])
    per_repeat.to_csv(output / "repeat_metrics.csv", index=False)
    summary = []
    for trait in TRAITS:
        group = per_repeat.loc[per_repeat.trait.eq(trait)]
        row = {"trait": trait, "n_materials": n, "n_repeats": REPEATS,
               "n_defined_r": int(group.pearson_r.notna().sum())}
        for metric in ("pearson_r", "rmse", "baseline_rmse", "relative_rmse", "rmse_improvement_pct"):
            for label, probability in (("q25", .25), ("median", .5), ("q75", .75)):
                row[f"{metric}_{label}"] = group[metric].quantile(probability)
        summary.append(row)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    print("Wrote out-of-fold predictions, per-repeat metrics, and summary.csv.", flush=True)


def add_gblup_command(commands):
    parser = commands.add_parser("run-study-gblup", help="Reproduce the study genomic prediction")
    add_genotype_dir_argument(parser)
    parser.add_argument("--plink", default="plink", help="PLINK 1.9 executable")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="A new directory for GBLUP results")
    mode.add_argument("--self-check", action="store_true", help="Run numerical checks without study inputs")
    parser.set_defaults(function=run_study_gblup)
