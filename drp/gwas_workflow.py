"""Reproduce the image-derived GWAS used in the lettuce study revision."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .gwas import calculate_kinship, convert_vcf, fam_rows, run_association, subset_plink_panel
from .images import STAGES, read_csv, write_csv
from .phenotypes import PCS, write_cultivar_tables


STUDY = Path(__file__).resolve().parent.parent / "study"
VCF = "lettuce_drp_qc_141.vcf.gz"
SAMPLES = "sample_mapping.csv"
ALLELES = "study_allele_order.tsv.gz"
COHORTS = ("full141", "last136")
STUDY_SUGGESTIVE_LOG10 = 6.41


def checksum(path, *, normalize_newlines=False):
    if not path.is_file():
        raise ValueError(f"Missing study genotype file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        if normalize_newlines:
            for line in handle:
                digest.update(line.removesuffix(b"\r\n") + b"\n" if line.endswith(b"\r\n") else line)
        else:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def read_study_panel(source):
    manifest = json.loads((STUDY / "gwas_panel.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["files"].items():
        if checksum(source / filename) != expected:
            raise ValueError(f"Study genotype file failed checksum verification: {filename}")
    rows = read_csv(source / SAMPLES)
    names = [row["cultivar"] for row in rows]
    if len(names) != manifest["samples"] or len(set(names)) != len(names):
        raise ValueError("The study sample map must have one row per genotyped cultivar")
    for order, row in enumerate(rows, 1):
        if (row["vcf_sample_id"] != row["cultivar"] or int(row["vcf_sample_order"]) != order
                or row["included_in_d44_gwas"] not in {"0", "1"}):
            raise ValueError("The study sample map contains an invalid identifier or sample order")
    d44 = [row["cultivar"] for row in rows if row["included_in_d44_gwas"] == "1"]
    if len(d44) != manifest["d44_samples"]:
        raise ValueError("The D44 cultivar count differs from the study manifest")
    return manifest, {"full141": names, "last136": d44}


def prepare_genotypes(source, work, manifest, names, plink, *, include_d44=True):
    cohorts = COHORTS if include_d44 else COHORTS[:1]
    paths = {cohort: work / cohort / "input" for cohort in cohorts}
    for prefix in paths.values():
        prefix.parent.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=work) as temporary:
        order_files = [Path(temporary) / f"{cohort}.tsv" for cohort in cohorts]
        with ExitStack() as files:
            packed = files.enter_context(gzip.open(source / ALLELES, "rb"))
            full = files.enter_context(order_files[0].open("wb"))
            d44 = files.enter_context(order_files[1].open("wb")) if include_d44 else None
            count = 0
            for line in packed:
                variant, a2_full, a2_d44 = line.split()
                full.write(variant + b"\t" + a2_full + b"\n")
                if d44 is not None:
                    d44.write(variant + b"\t" + a2_d44 + b"\n")
                count += 1
        if count != manifest["snps"]:
            raise ValueError("The allele-order table differs from the study SNP count")
        whole = paths["full141"]
        convert_vcf(source / VCF, whole, plink, allele_order=order_files[0],
                    log=whole.parent / "plink.stdout.log")
        if include_d44:
            selected_ids = set(names["last136"])
            selected = [(fid, iid) for fid, iid in fam_rows(whole) if iid in selected_ids]
            endpoint = paths["last136"]
            subset_plink_panel(whole, selected, endpoint, plink, allele_order=order_files[1],
                               log=endpoint.parent / "plink.stdout.log")
    for cohort, prefix in paths.items():
        if [iid for _, iid in fam_rows(prefix)] != names[cohort]:
            raise ValueError(f"The PLINK sample order differs from the study order for {cohort}")
        for extension, expected in manifest["panels"][cohort].items():
            # PLINK writes CRLF on Windows and LF on Linux for the same BIM records.
            path = prefix.with_suffix(f".{extension}")
            if checksum(path, normalize_newlines=extension == "bim") != expected:
                raise ValueError(f"Prepared {cohort} .{extension} differs from the archived study panel")
        print(f"Verified {cohort} genotype files for {len(names[cohort])} cultivars.", flush=True)
    return paths


def prepare_study_jobs(output, names):
    drps = output / "phenotypes" / "drps"
    tips = output / "phenotypes" / "tips"
    write_cultivar_tables(STUDY / "image_level_drps.csv", drps)
    write_cultivar_tables(STUDY / "image_level_tips.csv", tips)
    stages = ("all", *STAGES.values())
    jobs = []
    for stage in stages:
        cohort = "last136" if stage == "D44" else "full141"
        specimens = names[cohort]
        traits = [(drps, trait) for trait in (PCS if stage == "all" else ("PC1",))]
        if stage != "all":
            traits.extend((tips, trait) for trait in ("area", "solidity"))
        tables = {folder: {row["cultivar"]: row for row in read_csv(folder / f"{stage}.csv")}
                  for folder in {folder for folder, _ in traits}}
        for folder, table in tables.items():
            if set(names["full141"]).intersection(table) != set(specimens):
                raise ValueError(f"Unexpected genotyped cultivar IDs in {folder.name}/{stage}.csv")
        for folder, trait in traits:
            job = f"{stage}_{trait}"
            directory = output / "associations" / job
            directory.mkdir(parents=True, exist_ok=False)
            values = [float(tables[folder][name][trait]) for name in specimens]
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Non-finite study phenotype: {job}")
            (directory / "phenotypes.txt").write_text(
                "".join(f"{value:.12g}\n" for value in values), encoding="utf-8")
            (directory / "accessions.txt").write_text(
                "".join(f"{name}\n" for name in specimens), encoding="utf-8")
            jobs.append({"job": job, "stage": stage, "trait": trait, "cohort": cohort,
                         "n_cultivars": len(specimens)})
    write_csv(output / "jobs.csv", jobs)
    return jobs


def run_study_gwas(args):
    source = args.genotype_dir.resolve()
    manifest, names = read_study_panel(source)
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = prepare_study_jobs(output, names)
    prefixes = prepare_genotypes(source, output / "genotypes", manifest, names, args.plink)

    def prepare_kinship(cohort):
        prefix = prefixes[cohort]
        return calculate_kinship(prefix, prefix.parent, args.gemma,
                                 log=prefix.parent / "gemma_kinship.stdout.log")

    with ThreadPoolExecutor(max_workers=min(args.workers, len(COHORTS))) as pool:
        kinships = dict(zip(COHORTS, pool.map(prepare_kinship, COHORTS)))
    print(f"Prepared {len(jobs)} association jobs and both centered relatedness matrices.", flush=True)
    if args.prepare_only:
        return

    def execute(job):
        directory = output / "associations" / job["job"]
        cohort = job["cohort"]
        print(f"Running {job['job']} ({job['n_cultivars']} cultivars).", flush=True)
        stats = run_association(prefixes[cohort], kinships[cohort], directory / "phenotypes.txt",
                                directory, args.gemma, log=directory / "gemma.stdout.log",
                                suggestive_log10=STUDY_SUGGESTIVE_LOG10)
        print(f"Finished {job['job']} with {stats['n_tested_snps']:,} Wald tests.", flush=True)
        return {**job, **stats}

    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        summary = list(pool.map(execute, jobs))
    write_csv(output / "summary.csv", summary)


def add_genotype_dir_argument(parser):
    genotype_root = Path("data/lettuce_genotypes")
    default_genotypes = genotype_root / "Data S2"
    legacy_genotypes = genotype_root / "genotypes"
    if not default_genotypes.is_dir() and legacy_genotypes.is_dir():
        default_genotypes = legacy_genotypes
    parser.add_argument("--genotype-dir", type=Path, default=default_genotypes)


def add_study_gwas_command(commands, positive_int):
    parser = commands.add_parser("run-study-gwas", help="Run all study DRP, Area, and Solidity GWAS")
    add_genotype_dir_argument(parser)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--prepare-only", action="store_true", help="Write and verify inputs without association tests")
    parser.add_argument("--gemma", default="gemma")
    parser.add_argument("--plink", default="plink")
    parser.set_defaults(function=run_study_gwas)
