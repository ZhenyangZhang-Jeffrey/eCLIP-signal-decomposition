#!/usr/bin/env python
# Download from ENCODE what prep.py needs and register it in encode_files.json (entries whose file exists are left alone).
# --cell: BAMs and RSEM tables of the RNA-seq experiment named in the registry (a new cell line needs
# "<cell>": {"experiment": "<total RNA-seq accession>"} there first); --rbp --cell: BAMs of the two replicates and of the
# input control of the protein's eCLIP experiment (--experiment ENCSR... when there are several).
# Requests carry only "Accept: application/json"; downloads are checked against their md5, BAM files are indexed.
# Usage: python scripts/download.py --cell K562        python scripts/download.py --rbp RBFOX2 --cell K562
import argparse, hashlib, json, os, sys, urllib.error, urllib.parse, urllib.request

import pysam

import config

API = "https://www.encodeproject.org"


def get(path):
    try:
        with urllib.request.urlopen(urllib.request.Request(API + path, headers={"Accept": "application/json"})) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"ENCODE: {API + path} -> HTTP {e.code} (no such record or no result)")


def by_replicate(files, what, **want):          # released GRCh38 files that match, keyed by biological replicate (exactly one each)
    out = {}
    for f in files:
        if f.get("status") == "released" and f.get("assembly") == "GRCh38" and all(f.get(k) == v for k, v in want.items()):
            out.setdefault(tuple(f["biological_replicates"]), []).append(f)
    if not out or any(len(k) != 1 or len(v) != 1 for k, v in out.items()):
        sys.exit(f"{what}: expected exactly one file per replicate, found " + str({k: [f['accession'] for f in v] for k, v in out.items()}))
    return {k[0]: v[0] for k, v in out.items()}


def rnaseq_files(cell, reg):                    # BAMs and RSEM tables of the RNA-seq experiment on the annotation in use (GENCODE V29)
    acc = reg["rnaseq"].get(cell, {}).get("experiment")
    if not acc:
        sys.exit(f'encode_files.json has no rnaseq entry for {cell}: add "{cell}": {{"experiment": "ENCSR..."}} (its total RNA-seq experiment) first')
    files = [f for f in get(f"/experiments/{acc}/?frame=embedded")["files"] if f.get("genome_annotation") == "V29"]
    ta = {f["@id"] for f in files if f["output_type"] == "transcriptome alignments"}   # RSEM tables derive from the transcriptome alignments (kallisto's do not)
    bam = by_replicate(files, f"{acc} BAM", file_format="bam", output_type="alignments")
    rsem = by_replicate([f for f in files if ta & set(f.get("derived_from", []))], f"{acc} RSEM", file_format="tsv", output_type="transcript quantifications")
    return ({f"bam/rep{n}": (bam[n], f"rnaseq_{cell}/{cell}_total_wholecell_rep{n}.{bam[n]['accession']}.bam") for n in (1, 2)}
            | {f"rsem/rep{n}": (rsem[n], f"rnaseq_quant/{cell}_rsem_rep{n}.{rsem[n]['accession']}.tsv") for n in (1, 2)})


def eclip_files(rbp, cell, experiment=None):                   # the eCLIP experiment of the protein in the cell line: BAMs of both replicates and of the input control
    q = urllib.parse.urlencode({"type": "Experiment", "assay_title": "eCLIP", "target.label": rbp, "biosample_ontology.term_name": cell, "status": "released", "format": "json", "frame": "object"})
    hits = get(f"/search/?{q}")["@graph"]
    if experiment:
        hits = [h for h in hits if h["accession"] == experiment]
    if len(hits) != 1 or len(hits[0].get("possible_controls", [])) != 1:
        sys.exit(f"{rbp} / {cell}: expected one eCLIP experiment with one control "
                 "(pick one with --experiment), found " + str([(h["accession"], h.get("possible_controls")) for h in hits]))
    ip = by_replicate(get(f"{hits[0]['@id']}?frame=embedded")["files"], f"{hits[0]['accession']} BAM", file_format="bam", output_type="alignments")
    ctl = by_replicate(get(f"{hits[0]['possible_controls'][0]}?frame=embedded")["files"], "control BAM", file_format="bam", output_type="alignments")
    if set(ip) != {1, 2} or len(ctl) != 1:
        sys.exit(f"{rbp} / {cell}: two replicates and one control are needed, found replicates {sorted(ip)} and {len(ctl)} control file(s)")
    lib = {"rep1": ip[1], "rep2": ip[2], "SMInput": next(iter(ctl.values()))}
    return {k: (f, f"{rbp}_{cell}/{rbp}_{cell}_{k}.{f['accession']}.bam") for k, f in lib.items()}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(f, rel):                              # download one file (kept only when the md5 matches), index a BAM
    dst = config.raw(rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not (os.path.exists(dst) and md5(dst) == f["md5sum"]):
        print(f"  downloading {f['accession']} ({f['file_size'] / 1e6:,.0f} MB) -> {dst}", flush=True)
        urllib.request.urlretrieve(API + f["href"], dst + ".part")
        if md5(dst + ".part") != f["md5sum"]:
            os.remove(dst + ".part")
            sys.exit(f"{f['accession']}: md5 mismatch, incomplete download, run again")
        os.replace(dst + ".part", dst)
    if dst.endswith(".bam") and not os.path.exists(dst + ".bai"):
        pysam.index(dst)


def main():
    ap = argparse.ArgumentParser(description="download ENCODE files and register them: download.py --cell CELL [--rbp RBP]")
    ap.add_argument("--cell", required=True, help="cell line")
    ap.add_argument("--rbp", help="protein; without it only the RNA-seq files of the cell line")
    ap.add_argument("--experiment", help="which eCLIP experiment when there are several")
    a = ap.parse_args()
    reg = config.registry()
    # entries that are registered with their file in place are skipped
    entry = reg["eclip"].setdefault(f"{a.rbp}/{a.cell}", {}) if a.rbp else reg["rnaseq"].get(a.cell, {})
    have = ({k: entry.get(k) for k in ("rep1", "rep2", "SMInput")} if a.rbp else
            {f"{kind}/{rep}": entry.get(kind, {}).get(rep) for kind in ("bam", "rsem") for rep in ("rep1", "rep2")})
    lacking = [k for k, rel in have.items() if not (rel and os.path.exists(config.raw(rel)))]
    if not lacking:
        return print(f"{a.rbp or 'RNA-seq'} / {a.cell}: everything is in place")
    found = eclip_files(a.rbp, a.cell, a.experiment) if a.rbp else rnaseq_files(a.cell, reg)
    for k in lacking:
        f, rel = found[k]
        fetch(f, rel)
        if a.rbp:
            entry[k] = rel
        else:
            entry.setdefault(k.split("/")[0], {})[k.split("/")[1]] = rel
        json.dump(reg, open(config.REGISTRY, "w"), indent=1)
        print(f"  {k}: {rel}")


if __name__ == "__main__":
    main()
