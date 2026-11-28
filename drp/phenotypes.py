"""Build cultivar-level phenotypes from image-level study tables."""

import numpy as np

from .images import KEY, STAGES, TRAITS


PCS = tuple(f"PC{i}" for i in range(1, 11))


def write_cultivar_tables(input_path, output_dir):
    import pandas as pd

    source = pd.read_csv(input_path, dtype={field: str for field in KEY})
    columns = [field for field in PCS + TRAITS if field in source]
    if not columns or source.empty or source[list(KEY)].isna().any().any() or source.duplicated(list(KEY)).any():
        raise ValueError("Expected numeric phenotypes and unique cultivar, plant_id, date rows")
    if not source.date.isin(STAGES).all():
        raise ValueError(f"Date must be one of {', '.join(STAGES)}")
    source[columns] = source[columns].apply(pd.to_numeric)
    if not np.isfinite(source[columns].to_numpy()).all():
        raise ValueError("Phenotype columns contain non-finite values")
    output_dir.mkdir(parents=True, exist_ok=False)
    plant = source.groupby(["cultivar", "plant_id"], sort=True)[columns].mean()
    plant.groupby("cultivar")[columns].mean().to_csv(output_dir / "all.csv")
    for date, rows in source.groupby("date"):
        rows.groupby("cultivar", sort=True)[columns].mean().to_csv(output_dir / f"{STAGES[date]}.csv")
