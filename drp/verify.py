"""Check the packaged model and image traits against the study examples."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PCS = [f"PC{i}" for i in range(1, 11)]
TIPS = ["area", "perimeter", "solidity", "circularity", "mean_green", "rg_ratio"]


def verify(_args=None):
    import numpy as np
    import pandas as pd

    artifacts = json.loads((ROOT / "models/model_artifacts.json").read_text(encoding="utf-8"))
    for name, info in artifacts["files"].items():
        model_file = ROOT / "models" / name
        digest = sha256()
        with model_file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1048576), b""):
                digest.update(chunk)
        if digest.hexdigest() != info["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}. Run git lfs pull to retrieve the packaged weights.")

    expected = pd.read_csv(ROOT / "examples/expected_phenotypes.csv").set_index("sample_id")
    shared = ["--manifest", "examples/image_manifest.csv", "--image-root", "examples"]
    with TemporaryDirectory() as temporary:
        for command, metrics, tolerance in (("extract-drps", PCS, 2e-3), ("extract-tips", TIPS, 1e-6)):
            output = Path(temporary) / f"{command}.csv"
            subprocess.run([sys.executable, "-m", "drp", command, *shared, "--out", str(output)],
                           cwd=ROOT, check=True)
            actual = pd.read_csv(output).set_index("sample_id")
            assert actual.index.is_unique and set(actual.index) == set(expected.index), command
            actual = actual.loc[expected.index, metrics].to_numpy()
            reference = expected[metrics].to_numpy()
            np.testing.assert_allclose(actual, reference, atol=tolerance, rtol=0.0)
            print(f"{command}: {len(expected)} examples matched, max absolute error {np.abs(actual-reference).max():.3g}")


if __name__ == "__main__":
    verify()
