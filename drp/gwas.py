"""Prepare PLINK inputs and run GEMMA for a single phenotype."""

from pathlib import Path
import math
import os
import shutil
import subprocess
import tempfile

from .images import read_csv


def gemma_env():
    return dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                SINGULARITYENV_OPENBLAS_NUM_THREADS="1", SINGULARITYENV_OMP_NUM_THREADS="1")


def read_fam(prefix):
    rows = [line.split() for line in Path(f"{prefix}.fam").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(len(row) != 6 for row in rows) or len({row[1] for row in rows}) != len(rows):
        raise ValueError("PLINK FAM must provide a unique accession in its IID column")
    return rows


def fam_rows(prefix):
    return [(row[0], row[1]) for row in read_fam(prefix)]


def set_fam_placeholder(source, destination):
    rows = read_fam(source)
    Path(f"{destination}.fam").write_text(
        "".join("\t".join(row[:5] + ["1"]) + "\n" for row in rows), encoding="utf-8")


def run_tool(command, log=None):
    if log is None:
        subprocess.run(command, check=True, env=gemma_env())
        return
    with log.open("w", encoding="utf-8") as handle:
        try:
            subprocess.run(command, check=True, env=gemma_env(), stdout=handle, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"{command[0]} failed with exit code {error.returncode}. See {log}") from error


def convert_vcf(vcf, prefix, plink, *, allele_order=None, log=None):
    if not vcf.is_file():
        raise ValueError(f"Missing QC genotype input: {vcf}")
    command = [plink, "--vcf", str(vcf), "--double-id", "--allow-extra-chr",
               "--threads", "2", "--make-bed", "--out", str(prefix)]
    if allele_order is not None:
        command.extend(["--a2-allele", str(allele_order), "2", "1", "--keep-allele-order"])
    run_tool(command, log)
    set_fam_placeholder(prefix, prefix)


def subset_plink_panel(prefix, selected, destination, plink, *, allele_order=None, log=None):
    keep = destination.parent / f"{destination.name}.keep.txt"
    keep.write_text("".join(f"{fid}\t{iid}\n" for fid, iid in selected), encoding="utf-8")
    command = [plink, "--bfile", str(prefix), "--keep", str(keep), "--make-bed",
               "--allow-extra-chr", "--threads", "2", "--out", str(destination)]
    if allele_order is not None:
        command.extend(["--a2-allele", str(allele_order), "2", "1", "--keep-allele-order"])
    run_tool(command, log)


def calculate_kinship(prefix, output, gemma, *, log=None):
    run_tool([gemma, "-bfile", str(prefix), "-gk", "1", "-outdir", str(output), "-o", "kinship"], log)
    kinship = output / "kinship.cXX.txt"
    if not kinship.is_file():
        raise ValueError(f"GEMMA did not write a centered relatedness matrix in {output}")
    return kinship


def run_association(prefix, kinship, aligned, output, gemma, *, log=None, suggestive_log10=None):
    run_tool([gemma, "-bfile", str(prefix), "-k", str(kinship), "-lmm", "4", "-p", str(aligned),
              "-outdir", str(output), "-o", "association"], log)
    return summarize_association(output, suggestive_log10=suggestive_log10)


def summarize_association(output, *, suggestive_log10=None):
    import pandas as pd

    association = output / "association.assoc.txt"
    if not association.is_file():
        raise ValueError(f"GEMMA did not return an association table in {output}")
    tests = sum(int(chunk.p_wald.notna().sum()) for chunk in pd.read_csv(
        association, sep="\t", usecols=["p_wald"], chunksize=250_000))
    if tests < 1:
        raise ValueError("GEMMA did not return any Wald tests")
    suggestive = 1 / tests if suggestive_log10 is None else 10 ** -suggestive_log10
    suggestive_label = ("p < 1/M" if suggestive_log10 is None
                        else f"-log10(p) > {suggestive_log10:g}")
    bonferroni = 0.05 / tests
    n_suggestive, n_bonferroni = 0, 0
    with (output / "suggestive_hits.csv").open("w", encoding="utf-8", newline="") as handle:
        for index, chunk in enumerate(pd.read_csv(association, sep="\t", chunksize=250_000)):
            hits = chunk.loc[chunk.p_wald.lt(suggestive)]
            hits.to_csv(handle, index=False, header=(index == 0))
            n_suggestive += len(hits)
            n_bonferroni += int(chunk.p_wald.lt(bonferroni).sum())
    (output / "thresholds.txt").write_text(
        f"# Tested SNPs\n{tests}\n# Suggestive {suggestive_label}\n{suggestive:.12g}\n"
        f"# Bonferroni p < 0.05/M\n{bonferroni:.12g}\n", encoding="utf-8")
    return {"n_tested_snps": tests, "suggestive_p": suggestive, "bonferroni_p": bonferroni,
            "n_suggestive": n_suggestive, "n_bonferroni": n_bonferroni}


def run_gwas(args):
    source = read_csv(args.input)
    if not source or "cultivar" not in source[0] or args.trait not in source[0]:
        raise ValueError("Use an aggregate table with cultivar and the requested trait")
    values = {row["cultivar"]: float(row[args.trait]) for row in source if row["cultivar"] and row[args.trait]}
    if len(values) != len(source) or not all(map(math.isfinite, values.values())):
        raise ValueError("Each accession must have a unique finite phenotype")
    output = args.out_dir.resolve()
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        prefix = work / "genotypes"
        if args.vcf is not None:
            convert_vcf(args.vcf.resolve(), prefix, args.plink)
        else:
            source_prefix = args.bfile.resolve()
            for suffix in (".bed", ".bim", ".fam"):
                source_file = Path(f"{source_prefix}{suffix}")
                if not source_file.is_file():
                    raise ValueError(f"Missing QC genotype input: {source_file}")
                if suffix != ".fam":
                    target = Path(f"{prefix}{suffix}")
                    try:
                        os.link(source_file, target)
                    except OSError:
                        shutil.copyfile(source_file, target)
            set_fam_placeholder(source_prefix, prefix)
        accessions = fam_rows(prefix)
        selected = [row for row in accessions if row[1] in values]
        if len(selected) < 3:
            raise ValueError("Fewer than three genotyped accessions have the requested trait")
        if len(selected) != len(accessions):
            subset = work / "subset"
            subset_plink_panel(prefix, selected, subset, args.plink)
            set_fam_placeholder(subset, subset)
            prefix = subset
        order = fam_rows(prefix)
        if set(order) != set(selected):
            raise ValueError("PLINK samples differ from the phenotype-aligned set")
        output.mkdir(parents=True, exist_ok=False)
        aligned = output / "phenotypes.txt"
        aligned.write_text("".join(f"{values[iid]:.16g}\n" for _, iid in order), encoding="utf-8")
        (output / "accessions.txt").write_text("".join(f"{iid}\n" for _, iid in order), encoding="utf-8")
        kinship = calculate_kinship(prefix, output, args.gemma)
        run_association(prefix, kinship, aligned, output, args.gemma)


def add_gwas_command(commands):
    parser = commands.add_parser("run-gwas", aliases=["gwas"], help="Run GEMMA on supplied QC VCF or PLINK genotypes")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--trait", required=True)
    genotype = parser.add_mutually_exclusive_group(required=True)
    genotype.add_argument("--bfile", type=Path)
    genotype.add_argument("--vcf", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--gemma", default="gemma")
    parser.add_argument("--plink", default="plink")
    parser.set_defaults(function=run_gwas)
