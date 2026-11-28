"""Align one study phenotype to external QC genotypes and run GEMMA."""

from pathlib import Path
import math
import os
import subprocess
import tempfile

from .images import read_csv


def fam_rows(prefix):
    rows = [line.split() for line in Path(f"{prefix}.fam").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(len(row) < 6 for row in rows) or len({row[1] for row in rows}) != len(rows):
        raise ValueError("PLINK FAM must provide a unique accession in its IID column")
    return [(row[0], row[1]) for row in rows]


def run_gwas(args):
    import pandas as pd

    source = read_csv(args.input)
    if not source or "cultivar" not in source[0] or args.trait not in source[0]:
        raise ValueError("Use an aggregate table with cultivar and the requested trait")
    values = {row["cultivar"]: float(row[args.trait]) for row in source if row["cultivar"] and row[args.trait]}
    if len(values) != len(source) or not all(map(math.isfinite, values.values())):
        raise ValueError("Each accession must have a unique finite phenotype")
    prefix = args.bfile.resolve()
    for suffix in (".bed", ".bim", ".fam"):
        if not Path(f"{prefix}{suffix}").is_file():
            raise ValueError(f"Missing QC genotype input: {prefix}{suffix}")
    accessions = fam_rows(prefix)
    selected = [row for row in accessions if row[1] in values]
    if len(selected) < 3:
        raise ValueError("Fewer than three genotyped accessions have the requested trait")
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        if len(selected) != len(accessions):
            keep = work / "keep.txt"
            keep.write_text("".join(f"{fid}\t{iid}\n" for fid, iid in selected), encoding="utf-8")
            subset = work / "genotypes"
            subprocess.run([args.plink, "--bfile", str(prefix), "--keep", str(keep), "--make-bed",
                            "--allow-extra-chr", "--out", str(subset)], check=True, env=env)
            prefix = subset
        order = fam_rows(prefix)
        if set(order) != set(selected):
            raise ValueError("PLINK samples differ from the phenotype-aligned set")
        aligned = output / "phenotypes.txt"
        aligned.write_text("".join(f"{values[iid]:.16g}\n" for _, iid in order), encoding="utf-8")
        (output / "accessions.txt").write_text("".join(f"{iid}\n" for _, iid in order), encoding="utf-8")
        common = [args.gemma, "-bfile", str(prefix)]
        subprocess.run(common + ["-gk", "1", "-outdir", str(output), "-o", "kinship"], check=True, env=env)
        kinship = output / "kinship.cXX.txt"
        subprocess.run(common + ["-k", str(kinship), "-lmm", "4", "-p", str(aligned),
                                 "-outdir", str(output), "-o", "association"], check=True, env=env)
    assoc = pd.read_csv(output / "association.assoc.txt", sep="\t")
    tests = int(assoc.p_wald.notna().sum())
    if tests < 1:
        raise ValueError("GEMMA did not return any Wald tests")
    assoc.loc[assoc.p_wald.lt(1 / tests)].to_csv(output / "suggestive_hits.csv", index=False)
    (output / "thresholds.txt").write_text(
        f"# Tested SNPs\n{tests}\n# Suggestive p < 1/M\n{1/tests:.12g}\n"
        f"# Bonferroni p < 0.05/M\n{0.05/tests:.12g}\n", encoding="utf-8")


def add_gwas_command(commands):
    parser = commands.add_parser("run-gwas", aliases=["gwas"], help="Run GEMMA on supplied QC PLINK genotypes")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--trait", required=True)
    parser.add_argument("--bfile", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--gemma", default="gemma")
    parser.add_argument("--plink", default="plink")
    parser.set_defaults(function=run_gwas)
