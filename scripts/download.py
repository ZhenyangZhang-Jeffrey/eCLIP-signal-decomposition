#!/usr/bin/env python
# 从 ENCODE 下载 prep.py 要用的文件,并登记到 encode_files.json(已登记且文件在的不动)。
#   python scripts/download.py --cell K562                 RNA-seq:registry 里写的那个实验的两个 BAM 和两个 RSEM 转录本定量表
#   python scripts/download.py --rbp RBFOX2 --cell K562    eCLIP:查出这个蛋白在这个细胞系的实验,下两个重复和 input 对照的 BAM
#     这个蛋白在这个细胞系有不止一个 eCLIP 实验时,加 --experiment ENCSR... 指定用哪一个(如 K562 的 HNRNPK、SRSF1)
# 新细胞系先在 encode_files.json 的 rnaseq 里写上 "<细胞系>": {"experiment": "<total RNA-seq 实验号>"}。
# 请求里只有 Accept: application/json,不带任何身份信息;下载后核对 md5,BAM 建索引。
#
# Download from ENCODE what prep.py needs and register it in encode_files.json (entries whose file exists are left alone).
# --cell: the two alignment BAMs and the two RSEM transcript quantifications of the RNA-seq experiment named in the registry
# (a new cell line needs "<cell>": {"experiment": "<total RNA-seq accession>"} there first). --rbp --cell: the eCLIP experiment
# of the protein in the cell line is looked up, the BAMs of its two replicates and of its input control are fetched
# (--experiment ENCSR... picks one when the protein has several eCLIP experiments in the cell line).
# Requests carry only "Accept: application/json"; every download is checked against its md5, BAM files are indexed.
import argparse, hashlib, json, os, sys, urllib.error, urllib.parse, urllib.request

import pysam

import config

API = "https://www.encodeproject.org"


def get(path):                                  # ENCODE REST API,返回 JSON / one JSON object from the ENCODE REST API
    try:
        with urllib.request.urlopen(urllib.request.Request(API + path, headers={"Accept": "application/json"})) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"ENCODE: {API + path} -> HTTP {e.code}(没有这个条目或没有结果 / no such record or no result)")


def by_replicate(files, what, **want):          # 符合条件的已发布 GRCh38 文件,按生物学重复编号;每个重复必须恰好一个 / the released GRCh38 files that match, keyed by biological replicate; exactly one per replicate
    out = {}
    for f in files:
        if f.get("status") == "released" and f.get("assembly") == "GRCh38" and all(f.get(k) == v for k, v in want.items()):
            out.setdefault(tuple(f["biological_replicates"]), []).append(f)
    if not out or any(len(k) != 1 or len(v) != 1 for k, v in out.items()):
        sys.exit(f"{what}:每个重复应当恰好一个文件,找到 / expected exactly one file per replicate, found " + str({k: [f['accession'] for f in v] for k, v in out.items()}))
    return {k[0]: v[0] for k, v in out.items()}


def rnaseq_files(cell, reg):                    # RNA-seq 实验里和注释版本(GENCODE V29)一致的 BAM 和 RSEM 定量表 / the BAMs and RSEM tables of the RNA-seq experiment on the annotation in use (GENCODE V29)
    acc = reg["rnaseq"].get(cell, {}).get("experiment")
    if not acc:
        sys.exit(f'encode_files.json 的 rnaseq 里没有 {cell}:先写上 "{cell}": {{"experiment": "ENCSR..."}} / add the total RNA-seq experiment of {cell} to the registry first')
    files = [f for f in get(f"/experiments/{acc}/?frame=embedded")["files"] if f.get("genome_annotation") == "V29"]
    ta = {f["@id"] for f in files if f["output_type"] == "transcriptome alignments"}   # RSEM 的表由转录组比对得出(kallisto 的不是)/ RSEM tables derive from the transcriptome alignments (kallisto's do not)
    bam = by_replicate(files, f"{acc} BAM", file_format="bam", output_type="alignments")
    rsem = by_replicate([f for f in files if ta & set(f.get("derived_from", []))], f"{acc} RSEM", file_format="tsv", output_type="transcript quantifications")
    return ({f"bam/rep{n}": (bam[n], f"rnaseq_{cell}/{cell}_total_wholecell_rep{n}.{bam[n]['accession']}.bam") for n in (1, 2)}
            | {f"rsem/rep{n}": (rsem[n], f"rnaseq_quant/{cell}_rsem_rep{n}.{rsem[n]['accession']}.tsv") for n in (1, 2)})


def eclip_files(rbp, cell, experiment=None):                   # 这个蛋白 x 细胞系的 eCLIP 实验:两个重复和 input 对照的比对 BAM / the eCLIP experiment of the protein in the cell line: alignment BAMs of both replicates and of the input control
    q = urllib.parse.urlencode({"type": "Experiment", "assay_title": "eCLIP", "target.label": rbp, "biosample_ontology.term_name": cell, "status": "released", "format": "json", "frame": "object"})
    hits = get(f"/search/?{q}")["@graph"]
    if experiment:                              # 几个实验里指定的那一个 / the one named among several
        hits = [h for h in hits if h["accession"] == experiment]
    if len(hits) != 1 or len(hits[0].get("possible_controls", [])) != 1:
        sys.exit(f"{rbp} / {cell}:应当恰好一个 eCLIP 实验和一个对照实验(有几个时用 --experiment 指定),找到 / expected one eCLIP experiment with one control "
                 "(pick one with --experiment), found " + str([(h["accession"], h.get("possible_controls")) for h in hits]))
    ip = by_replicate(get(f"{hits[0]['@id']}?frame=embedded")["files"], f"{hits[0]['accession']} BAM", file_format="bam", output_type="alignments")
    ctl = by_replicate(get(f"{hits[0]['possible_controls'][0]}?frame=embedded")["files"], "control BAM", file_format="bam", output_type="alignments")
    if set(ip) != {1, 2} or len(ctl) != 1:
        sys.exit(f"{rbp} / {cell}:需要两个重复和一个对照 / two replicates and one control are needed, found replicates {sorted(ip)} and {len(ctl)} control file(s)")
    lib = {"rep1": ip[1], "rep2": ip[2], "SMInput": next(iter(ctl.values()))}
    return {k: (f, f"{rbp}_{cell}/{rbp}_{cell}_{k}.{f['accession']}.bam") for k, f in lib.items()}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(f, rel):                              # 下载一个文件(md5 一致才算数),BAM 建索引 / download one file (kept only when the md5 matches), index a BAM
    dst = config.raw(rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not (os.path.exists(dst) and md5(dst) == f["md5sum"]):
        print(f"  下载 / downloading {f['accession']} ({f['file_size'] / 1e6:,.0f} MB) -> {dst}", flush=True)
        urllib.request.urlretrieve(API + f["href"], dst + ".part")
        if md5(dst + ".part") != f["md5sum"]:
            os.remove(dst + ".part")
            sys.exit(f"{f['accession']}:md5 不符,下载不完整,重新运行 / md5 mismatch, incomplete download, run again")
        os.replace(dst + ".part", dst)
    if dst.endswith(".bam") and not os.path.exists(dst + ".bai"):
        pysam.index(dst)


def main():
    ap = argparse.ArgumentParser(description="下载 ENCODE 文件并登记 / download ENCODE files and register them: download.py --cell CELL [--rbp RBP]")
    ap.add_argument("--cell", required=True, help="细胞系,如 K562 / cell line")
    ap.add_argument("--rbp", help="蛋白;不给就只下这个细胞系的 RNA-seq / protein; without it only the RNA-seq files of the cell line")
    ap.add_argument("--experiment", help="这个蛋白在这个细胞系有几个 eCLIP 实验时,用哪一个(ENCSR...)/ which eCLIP experiment when there are several")
    a = ap.parse_args()
    reg = config.registry()
    # 已登记且文件在的条目;全都在就不用联网 / entries that are registered with their file in place; nothing is fetched when none is lacking
    entry = reg["eclip"].setdefault(f"{a.rbp}/{a.cell}", {}) if a.rbp else reg["rnaseq"].get(a.cell, {})
    have = ({k: entry.get(k) for k in ("rep1", "rep2", "SMInput")} if a.rbp else
            {f"{kind}/{rep}": entry.get(kind, {}).get(rep) for kind in ("bam", "rsem") for rep in ("rep1", "rep2")})
    lacking = [k for k, rel in have.items() if not (rel and os.path.exists(config.raw(rel)))]
    if not lacking:
        return print(f"{a.rbp or 'RNA-seq'} / {a.cell}:都在,无需下载 / everything is in place")
    found = eclip_files(a.rbp, a.cell, a.experiment) if a.rbp else rnaseq_files(a.cell, reg)
    for k in lacking:
        f, rel = found[k]
        fetch(f, rel)
        if a.rbp:
            entry[k] = rel
        else:
            entry.setdefault(k.split("/")[0], {})[k.split("/")[1]] = rel
        json.dump(reg, open(config.REGISTRY, "w"), indent=1)                 # 每下完一个就登记 / registered as soon as each file is complete
        print(f"  {k}: {rel}")


if __name__ == "__main__":
    main()
