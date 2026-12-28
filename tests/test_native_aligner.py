"""Comprehensive tests for INTAGLIO native C++20/OpenMP FASTQ-to-Fragments ATAC aligner."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

import intaglio
from intaglio.aligner import (
    _default_whitelists,
    align_fastqs,
    build_index,
    detect_chemistry,
    detect_stream_roles,
    from_fastqs,
    inspect_index,
)

_RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")
NEXTERA_ME = "CTGTCTCTTATACACATCT"


def _rc(s: str) -> str:
    return s.translate(_RC_TRANS)[::-1]


def _load_wl_sample(which: str, n: int = 200) -> list[str]:
    """Decode first n barcodes from bundled lossless .iwl.gz whitelist."""
    import struct
    pairs = dict(_default_whitelists())
    raw = gzip.decompress(Path(pairs[which]).read_bytes())
    magic, klen, n_bc = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"IWL1" and klen == 16
    pos = 12
    prev = 0
    out = []
    bases = "ACGT"
    step = max(1, n_bc // n)
    for i in range(n_bc):
        d = 0
        sh = 0
        while True:
            b = raw[pos]; pos += 1
            d |= (b & 0x7F) << sh
            if not (b & 0x80):
                break
            sh += 7
        prev += d
        if i % step == 0 and len(out) < n:
            out.append("".join(bases[(prev >> (2 * (15 - j))) & 3] for j in range(16)))
    return out


def _write_fastq(path: Path, seqs: list[str], quals: list[str] | None = None, gz: bool = True) -> Path:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="ascii") as fh:
        for i, s in enumerate(seqs):
            q = quals[i] if quals is not None else ("I" * len(s))
            fh.write(f"@r{i}\n{s}\n+\n{q}\n")
    return path


def _make_synth_genome(tmp_path: Path, seed: int = 42) -> tuple[Path, dict[str, str]]:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    # chr1 (120 kb) + chr2 (80 kb) with a duplicated 2 kb paralog block for multi-mapper testing + macaque mito NC_005943.1 + NUMT
    c1 = "".join(bases[rng.integers(0, 4, size=120_000)])
    dup_block = c1[50_000:52_000]
    c1 = c1[:80_000] + dup_block + c1[82_000:]  # exact 2 kb repeat inside chr1
    c1 = c1[:30_000] + ("N" * 500) + c1[30_500:]  # N-gap
    c2 = "".join(bases[rng.integers(0, 4, size=80_000)])
    mito = "".join(bases[rng.integers(0, 4, size=16_569)])
    numt = "".join(bases[rng.integers(0, 4, size=12_000)])
    fa = tmp_path / "synth.fa"
    with open(fa, "w", encoding="ascii") as fh:
        fh.write(f">chr1 synthetic chromosome 1\n{c1}\n")
        fh.write(f">chr2 synthetic chromosome 2\n{c2}\n")
        fh.write(f">NC_005943.1 Macaca mulatta mitochondrion, complete genome\n{mito}\n")
        fh.write(f">chrUn_numt1 nuclear mitochondrial insertion\n{numt}\n")
    return fa, {"chr1": c1, "chr2": c2, "NC_005943.1": mito, "chrUn_numt1": numt}


def _simulate_atac_pair(seq: str, start: int, end: int, read_len: int, rng: np.random.Generator, n_snp: int = 0, indel: int = 0) -> tuple[str, str]:
    frag = seq[start:end]
    flen = len(frag)
    # R1 from 5' + strand, R2 from 5' - strand (RC); add Nextera ME read-through if flen < read_len!
    if flen >= read_len:
        r1 = frag[:read_len]
        r2 = _rc(frag[flen - read_len:])
    else:
        pad = (NEXTERA_ME * 4)[: read_len - flen]
        r1 = frag + pad
        r2 = _rc(frag) + pad

    def mutate(s: str, snps: int, ind: int) -> str:
        arr = list(s)
        if ind > 0 and len(arr) > 20:
            p = len(arr) // 2
            arr = arr[:p] + ["A"] * ind + arr[p : len(arr) - ind]
        elif ind < 0 and len(arr) > 20:
            p = len(arr) // 2
            arr = arr[:p] + arr[p - ind :] + ["C"] * (-ind)
        for _ in range(snps):
            p = int(rng.integers(3, min(len(arr), flen) - 3))
            choices = [b for b in "ACGT" if b != arr[p]]
            arr[p] = choices[int(rng.integers(0, 3))]
        return "".join(arr[:read_len])

    if n_snp > 0 or indel != 0:
        r1 = mutate(r1, n_snp, indel)
    return r1, r2


def test_index_build_inspect_and_organelle_detection(tmp_path: Path):
    fa, seqs = _make_synth_genome(tmp_path)
    idx_p = tmp_path / "synth.iidx"
    st = build_index(fa, idx_p, threads=2)
    assert st["k"] == 13
    assert st["s"] == 7
    assert st["t"] == 3
    assert st["n_contigs"] == 4
    assert st["n_organelle_contigs"] == 1
    assert st["n_entries"] > 10_000

    info = inspect_index(idx_p)
    org_map = {c["name"]: c["is_organelle"] for c in info["contigs"]}
    assert org_map["chr1"] is False
    assert org_map["chr2"] is False
    assert org_map["NC_005943.1"] is True
    assert org_map["chrUn_numt1"] is False  # NUMT must NOT be flagged as organelle!

    # Thread-count bit-exact index determinism (1 thread vs 4 threads)
    idx_1 = tmp_path / "synth_t1.iidx"
    idx_4 = tmp_path / "synth_t4.iidx"
    build_index(fa, idx_1, threads=1)
    build_index(fa, idx_4, threads=4)
    assert idx_1.read_bytes() == idx_4.read_bytes()


def test_all_sra_chemistry_torture_modes(tmp_path: Path):
    rng = np.random.default_rng(7)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 200)
    cr_bcs = _load_wl_sample("737K-cratac-v1", 200)

    # 1. Illumina 24-bp Multiome with mixed CAGACGCG + GGGGGGGG dark cycle (SRR37462512)
    s_ill = [("GGGGGGGG" if i % 3 == 0 else "CAGACGCG") + _rc(arc_bcs[i % 100]) for i in range(600)]
    c1 = detect_chemistry(_write_fastq(tmp_path / "ill.fq.gz", s_ill))
    assert c1["mode"] == "s8_24_rc"
    assert c1["whitelist_name"] == "atac_737K-arc-v1"
    assert c1["on_wl_exact_frac"] > 0.99

    # 2. MGI / AVITI 24-bp suffix spacer CGCGTCTG (SRR34870492 / SRR37114132)
    s_mgi = [arc_bcs[i % 100] + "CGCGTCTG" for i in range(600)]
    c2 = detect_chemistry(_write_fastq(tmp_path / "mgi.fq.gz", s_mgi))
    assert c2["mode"] == "s0_16_fwd"
    assert c2["whitelist_name"] == "atac_737K-arc-v1"

    # 3. 24-bp standalone scATAC with GTGTAGAT adapter tail (SRR30006479)
    s_cr = [cr_bcs[i % 100] + "GTGTAGAT" for i in range(600)]
    c3 = detect_chemistry(_write_fastq(tmp_path / "cr.fq.gz", s_cr))
    assert c3["mode"] == "s0_16_fwd"
    assert c3["whitelist_name"] == "737K-cratac-v1"

    # 4. 30-bp leading prefix + spacer (ATCTCG + CAGACGCG + 16bp RC)
    s_30 = ["ATCTCGCAGACGCG" + _rc(arc_bcs[i % 100]) for i in range(600)]
    c4 = detect_chemistry(_write_fastq(tmp_path / "p30.fq.gz", s_30))
    assert c4["mode"] == "s14_30_rc"
    assert c4["whitelist_name"] == "atac_737K-arc-v1"

    # 5. HARD MIXED TWO-LAYOUT FILE (SRR35319940: 40% AAAAAAAA+16bp RC + 60% 16bp RC+GTGTAGAT!)
    s_mix = []
    for i in range(1000):
        bc = cr_bcs[i % 150]
        if i % 5 < 2:
            s_mix.append("AAAAAAAA" + _rc(bc))
        else:
            s_mix.append(_rc(bc) + "GTGTAGAT")
    c5 = detect_chemistry(_write_fastq(tmp_path / "mix.fq.gz", s_mix))
    assert c5["mode"].startswith("multi_layout:")
    assert len(c5["layouts"]) == 2
    assert c5["on_wl_exact_frac"] > 0.99

    # 6. 40-bp combinatorial linkers (PRJNA1245282: 10bp + GGGAC + 10bp + GTCAG + 10bp with 3% linker errors)
    bases = np.array(list("ACGT"))
    s_comb = []
    for i in range(600):
        b1 = "".join(bases[rng.integers(0, 4, size=10)])
        b2 = "".join(bases[rng.integers(0, 4, size=10)])
        b3 = "".join(bases[rng.integers(0, 4, size=10)])
        lk1 = "GGAAC" if i % 30 == 0 else "GGGAC"
        lk2 = "GTTAG" if i % 35 == 0 else "GTCAG"
        s_comb.append(b1 + lk1 + b2 + lk2 + b3)
    c6 = detect_chemistry(_write_fastq(tmp_path / "comb.fq.gz", s_comb))
    assert c6["mode"] == "combinatorial_delinked"
    assert c6["effective_bc_len"] == 30
    assert c6["var_spans"] == [[0, 10], [15, 25], [30, 40]]

    # 7. 8-bp truncated barcode guard (PRJNA1259014)
    s_trunc = ["".join(bases[rng.integers(0, 4, size=8)]) for _ in range(400)]
    c7 = detect_chemistry(_write_fastq(tmp_path / "trunc.fq.gz", s_trunc))
    assert c7["is_truncated"] is True


@pytest.mark.parametrize("read_len", [35, 50, 75, 100])
def test_ground_truth_accuracy_short_nfr_snps_indels_and_multimappers(tmp_path: Path, read_len: int):
    rng = np.random.default_rng(100 + read_len)
    fa, seqs = _make_synth_genome(tmp_path)
    idx_p = tmp_path / "g.iidx"
    build_index(fa, idx_p, threads=2)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 20)

    r1s, r2s, cbs = [], [], []
    truth_unique = {}  # (chrom, start+4, end-5, bc) -> copy_count
    # Clean unique fragments (normal + short NFR 32..55bp + 1 SNP + 1-bp indel + PCR duplicates)
    for i in range(400):
        chrom = "chr1" if i % 2 == 0 else "chr2"
        seq = seqs[chrom]
        # Avoid N-gap [30000..30500] and duplicated paralog [50000..52000] & [80000..82000]
        if chrom == "chr1":
            st = int(rng.integers(1000, 28_000))
        else:
            st = int(rng.integers(1000, 75_000))
        if i % 5 == 0:
            flen = int(rng.integers(32, 56))   # Short NFR overlapping fragment (with Nextera read-through!)
        else:
            flen = int(rng.integers(80, 450))
        en = st + flen
        n_snp = 1 if (i % 7 == 0 and flen >= 40) else 0
        indel = 1 if (i % 13 == 0 and flen >= read_len + 10) else 0
        r1, r2 = _simulate_atac_pair(seq, st, en, read_len, rng, n_snp=n_snp, indel=indel)
        bc = arc_bcs[i % 10]
        # Encode as 24-bp Illumina Multiome with 1-bp error on 10% of barcodes!
        raw_bc = _rc(bc)
        if i % 10 == 0:
            alt = [b for b in "ACGT" if b != raw_bc[5]][0]
            raw_bc = raw_bc[:5] + alt + raw_bc[6:]
        cb_seq = ("GGGGGGGG" if i % 4 == 0 else "CAGACGCG") + raw_bc

        copies = 2 if i % 6 == 0 else 1
        for _ in range(copies):
            r1s.append(r1); r2s.append(r2); cbs.append(cb_seq)
        key = (chrom, st + 4, en - 5, bc)
        truth_unique[key] = truth_unique.get(key, 0) + copies

    # Add 50 true multi-mappers inside the exact 2 kb duplicated region [50200..51800] (must be filtered at min_mapq=30!)
    for i in range(50):
        st = int(rng.integers(50_200, 51_400))
        r1, r2 = _simulate_atac_pair(seqs["chr1"], st, st + 150, read_len, rng)
        r1s.append(r1); r2s.append(r2); cbs.append("CAGACGCG" + _rc(arc_bcs[0]))

    p1 = _write_fastq(tmp_path / f"r1_{read_len}.fq.gz", r1s)
    p2 = _write_fastq(tmp_path / f"r2_{read_len}.fq.gz", r2s)
    pc = _write_fastq(tmp_path / f"cb_{read_len}.fq.gz", cbs)
    out_frag = tmp_path / f"frags_{read_len}.tsv.gz"

    meta = align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=out_frag, threads=2)
    assert meta["chemistry"]["mode"] == "s8_24_rc"
    assert meta["bc_corrected_pairs"] > 0

    called = {}
    with gzip.open(out_frag, "rt", encoding="ascii") as fh:
        for line in fh:
            c, s, e, bc, cnt = line.rstrip("\n").split("\t")
            called[(c, int(s), int(e), bc)] = int(cnt)

    # Zero multi-mappers inside the exact 2 kb duplicated blocks [50000..52000] & [80000..82000]
    mm_leaks = sum(1 for (c, s, e, _) in called if c == "chr1" and ((50_000 <= s <= 52_000) or (80_000 <= s <= 82_000)))
    assert mm_leaks == 0

    # Exact coordinate & barcode precision/recall
    tp = sum(1 for k in called if k in truth_unique)
    prec = tp / max(1, len(called))
    rec = tp / max(1, len(truth_unique))
    assert prec >= 0.99, f"read_len={read_len}: precision={prec:.4f}"
    assert rec >= 0.96, f"read_len={read_len}: recall={rec:.4f}"

    # Verify exact PCR copy counts on matched fragments
    exact_cnt = sum(1 for k, v in called.items() if k in truth_unique and truth_unique[k] == v)
    assert exact_cnt == tp


def test_five_null_and_invariance_classes_plus_zero_copy_from_fastqs(tmp_path: Path):
    rng = np.random.default_rng(2026)
    fa, seqs = _make_synth_genome(tmp_path)
    idx_p = tmp_path / "null.iidx"
    build_index(fa, idx_p, threads=2)
    cr_bcs = _load_wl_sample("737K-cratac-v1", 20)

    # Null 1: Pure random decoy DNA reads -> 0 false fragments!
    bases = np.array(list("ACGT"))
    nr1 = ["".join(bases[rng.integers(0, 4, size=50)]) for _ in range(500)]
    nr2 = ["".join(bases[rng.integers(0, 4, size=50)]) for _ in range(500)]
    null_meta = align_fastqs(
        _write_fastq(tmp_path / "null1.fq.gz", nr1),
        _write_fastq(tmp_path / "null2.fq.gz", nr2),
        idx_p,
        out_fragments=tmp_path / "null_frags.tsv.gz",
        threads=2,
    )
    assert null_meta["unique_fragments"] == 0

    # Build a mixed two-layout scATAC dataset (simulating SRR35319940!) for invariance & zero-copy tests
    r1s, r2s, cbs = [], [], []
    for i in range(600):
        chrom = "chr1" if i % 2 == 0 else "chr2"
        st = int(rng.integers(2000, 25_000))
        flen = int(rng.integers(60, 300))
        r1, r2 = _simulate_atac_pair(seqs[chrom], st, st + flen, 50, rng)
        bc = cr_bcs[i % 12]
        # Mixed two-layout CB file!
        cb = ("AAAAAAAA" + _rc(bc)) if (i % 2 == 0) else (_rc(bc) + "GTGTAGAT")
        r1s.append(r1); r2s.append(r2); cbs.append(cb)

    p1 = _write_fastq(tmp_path / "a1.fq.gz", r1s)
    p2 = _write_fastq(tmp_path / "a2.fq.gz", r2s)
    pc = _write_fastq(tmp_path / "ac.fq.gz", cbs)

    # Test blind stream-role detection on scrambled order [cb, r2, r1]!
    roles = detect_stream_roles([pc, p2, p1], idx_p)
    assert roles["cb"] == str(pc)
    assert {roles["r1"], roles["r2"]} == {str(p1), str(p2)}

    # Base run (threads=1)
    f_t1 = tmp_path / "t1.tsv.gz"
    m_t1 = align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=f_t1, threads=1)
    assert m_t1["chemistry"]["mode"].startswith("multi_layout:")
    assert m_t1["unique_fragments"] >= 580

    # Invariance 2: Multi-thread bit-exact determinism (threads=1 vs threads=4)
    f_t4 = tmp_path / "t4.tsv.gz"
    align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=f_t4, threads=4)
    assert gzip.decompress(f_t1.read_bytes()) == gzip.decompress(f_t4.read_bytes())

    # Invariance 3: R1 <-> R2 mate swap symmetry -> identical fragments!
    f_swap = tmp_path / "swap.tsv.gz"
    align_fastqs(p2, p1, idx_p, cb=pc, out_fragments=f_swap, threads=2)
    assert gzip.decompress(f_t1.read_bytes()) == gzip.decompress(f_swap.read_bytes())

    # Invariance 4: Read-order permutation invariance -> identical fragments!
    perm = rng.permutation(len(r1s))
    ps1 = _write_fastq(tmp_path / "s1.fq.gz", [r1s[i] for i in perm])
    ps2 = _write_fastq(tmp_path / "s2.fq.gz", [r2s[i] for i in perm])
    psc = _write_fastq(tmp_path / "sc.fq.gz", [cbs[i] for i in perm])
    f_shuf = tmp_path / "shuf.tsv.gz"
    align_fastqs(ps1, ps2, idx_p, cb=psc, out_fragments=f_shuf, threads=2)
    assert gzip.decompress(f_t1.read_bytes()) == gzip.decompress(f_shuf.read_bytes())

    # Zero-copy from_fastqs() direct ChromatinDataset + Intaglio.from_fastqs() end-to-end!
    ds = from_fastqs([pc, p2, p1], index_path=idx_p, min_leaf_count=1, threads=2)
    assert ds.X_leaf.shape[0] == 12
    assert int(ds.cell_nfrag.sum()) == m_t1["unique_fragments"]
    assert ds.cell_gc_moments is not None and ds.cell_gc_moments.shape == (12, 4)
    assert np.all((ds.leaf_gc >= 0.0) & (ds.leaf_gc <= 1.0))

    # High-level Intaglio API
    eng = intaglio.Intaglio()
    ds2 = eng.from_fastqs(p1, p2, idx_p, cb=pc, min_leaf_count=1, threads=2)
    assert int(ds2.cell_nfrag.sum()) == m_t1["unique_fragments"]

def test_fastq_compression_parity_plain_gz1_gz9_multimember_bgzf(tmp_path: Path):
    """align_fastqs() and from_fastqs() produce bit-identical fragments across plain, gzip -1, gzip -9, and multi-member BGZF."""
    import struct, zlib

    rng = np.random.default_rng(232)
    fa, seqs = _make_synth_genome(tmp_path)
    idx_p = tmp_path / "compress_parity.iidx"
    build_index(fa, idx_p, threads=2)
    arc_bcs = _load_wl_sample("atac_737K-arc-v1", 10)

    r1s, r2s, cbs = [], [], []
    for i in range(300):
        chrom = "chr1" if i % 2 == 0 else "chr2"
        st = int(rng.integers(2000, 25_000))
        flen = int(rng.integers(55, 250))
        r1, r2 = _simulate_atac_pair(seqs[chrom], st, st + flen, 50, rng)
        r1s.append(r1); r2s.append(r2); cbs.append("CAGACGCG" + _rc(arc_bcs[i % 10]))

    def make_text(seq_list: list[str]) -> bytes:
        return "".join(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n" for i, s in enumerate(seq_list)).encode("ascii")

    def write_multimember_bgzf(path: Path, payload: bytes, chunk: int = 4096) -> Path:
        eof = bytes([
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, 0x42, 0x43, 2, 0,
            0x1b, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ])
        with open(path, "wb") as out:
            for off in range(0, len(payload), chunk):
                blk = payload[off : off + chunk]
                co = zlib.compressobj(level=3, method=zlib.DEFLATED, wbits=-15)
                cd = co.compress(blk) + co.flush()
                bsize = 18 + len(cd) + 8 - 1
                hdr = bytes([0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 6, 0, 0x42, 0x43, 2, 0]) + struct.pack("<H", bsize)
                ftr = struct.pack("<II", zlib.crc32(blk) & 0xFFFFFFFF, len(blk))
                out.write(hdr + cd + ftr)
            out.write(eof)
        return path

    b1, b2, bc = make_text(r1s), make_text(r2s), make_text(cbs)
    variants = {}
    # Plain uncompressed
    p_r1, p_r2, p_cb = tmp_path / "plain_r1.fq", tmp_path / "plain_r2.fq", tmp_path / "plain_cb.fq"
    p_r1.write_bytes(b1); p_r2.write_bytes(b2); p_cb.write_bytes(bc)
    variants["plain"] = (p_r1, p_r2, p_cb)
    # gzip -1 and gzip -9
    for lvl in (1, 9):
        g1, g2, gc = tmp_path / f"g{lvl}_r1.fq.gz", tmp_path / f"g{lvl}_r2.fq.gz", tmp_path / f"g{lvl}_cb.fq.gz"
        with gzip.open(g1, "wb", compresslevel=lvl) as f: f.write(b1)
        with gzip.open(g2, "wb", compresslevel=lvl) as f: f.write(b2)
        with gzip.open(gc, "wb", compresslevel=lvl) as f: f.write(bc)
        variants[f"gz{lvl}"] = (g1, g2, gc)
    # Multi-member BGZF
    variants["bgzf"] = (
        write_multimember_bgzf(tmp_path / "bgzf_r1.fq.gz", b1),
        write_multimember_bgzf(tmp_path / "bgzf_r2.fq.gz", b2),
        write_multimember_bgzf(tmp_path / "bgzf_cb.fq.gz", bc),
    )

    ref_tsv = None
    ref_x = None
    for name, (f1, f2, fc) in variants.items():
        out_f = tmp_path / f"out_{name}.tsv.gz"
        align_fastqs(f1, f2, idx_p, cb=fc, out_fragments=out_f, threads=2)
        tsv = gzip.decompress(out_f.read_bytes())
        ds = from_fastqs(f1, f2, idx_p, cb=fc, min_leaf_count=1, threads=2)
        if ref_tsv is None:
            ref_tsv = tsv
            ref_x = ds.X_leaf.toarray()
            assert len(ref_tsv) > 5000
        else:
            assert tsv == ref_tsv, f"align_fastqs mismatch on {name} vs plain!"
            assert np.array_equal(ds.X_leaf.toarray(), ref_x), f"from_fastqs mismatch on {name} vs plain!"

def test_midstream_concatenated_layout_switch_rescue(tmp_path: Path):
    """Verify automatic mid-stream layout discovery when a concatenated SRA file switches layouts after >65,536 reads!"""
    rng = np.random.default_rng(1322323)
    fa, seqs = _make_synth_genome(tmp_path)
    idx_p = tmp_path / "mid.iidx"
    build_index(fa, idx_p, threads=2)
    cr_bcs = _load_wl_sample("737K-cratac-v1", 20)

    # First 70,000 reads (> initial 50,000 probe AND > 65,536 batch 1): Layout A (s0_16_rc + GTGTAGAT)
    # Next 5,000 reads (batch 2): Layout B (AAAAAAAA + s8_24_rc) — simulating concatenated PRJNA1322323!
    r1s, r2s, cbs = [], [], []
    # Reuse 50 real simulated pairs cyclically so generation takes <0.1s!
    pool = []
    for i in range(50):
        st = 2000 + i * 400
        pool.append(_simulate_atac_pair(seqs["chr1"], st, st + 120, 50, rng))
    for i in range(70_000):
        s1, s2 = pool[i % 50]
        r1s.append(s1); r2s.append(s2); cbs.append(_rc(cr_bcs[i % 10]) + "GTGTAGAT")
    for i in range(5_000):
        s1, s2 = pool[i % 50]
        # Distinct barcodes (10..19) ONLY present in Layout B after read 70,000!
        r1s.append(s1); r2s.append(s2); cbs.append("AAAAAAAA" + _rc(cr_bcs[10 + (i % 10)]))

    p1 = _write_fastq(tmp_path / "m1.fq", r1s, gz=False)
    p2 = _write_fastq(tmp_path / "m2.fq", r2s, gz=False)
    pc = _write_fastq(tmp_path / "mc.fq", cbs, gz=False)
    out_f = tmp_path / "mid_out.tsv.gz"
    meta = align_fastqs(p1, p2, idx_p, cb=pc, out_fragments=out_f, threads=2)
    assert meta["chemistry"]["mode"].startswith("multi_layout:")
    assert len(meta["chemistry"]["layouts"]) == 2
    assert meta["n_unique_barcodes"] == 20  # Recovered ALL 10 Layout-A + ALL 10 Layout-B barcodes!
    assert meta["bc_rejected_pairs"] == 0




def test_v0153_from_fastqs_min_frags_per_cell_shard_consistency_and_validation(tmp_path: Path):
    """Ensure from_fastqs(min_frags_per_cell > 1) remaps shard cell_idx consistently with ds.barcodes
    (so downstream shard reads stay in-bounds) and align_fastqs validates bad numeric arguments."""
    rng = np.random.default_rng(15301)
    seq1 = "".join(np.array(list("ACGT"))[rng.integers(0, 4, 40_000)])
    fa = tmp_path / "ref.fa"
    fa.write_text(f">chr1\n{seq1}\n")
    idx_p = tmp_path / "ref.iidx"
    intaglio.build_index(fa, idx_p, threads=2)

    with pytest.raises(ValueError, match="min_mapq"):
        intaglio.align_fastqs(tmp_path / "a.fq", tmp_path / "b.fq", idx_p, min_mapq=-1)
    with pytest.raises(ValueError, match="max_insert"):
        intaglio.align_fastqs(tmp_path / "a.fq", tmp_path / "b.fq", idx_p, max_insert=0)

    wl_p = tmp_path / "wl.txt"
    bcs = ["ACGTACGTACGTACGT", "TGACTGACTGACTGAC", "CATGCATGCATGCATG"]
    wl_p.write_text("\n".join(bcs) + "\n")
    r1s, r2s, cbs = [], [], []
    counts = [12, 2, 12]
    for bi, cnt in enumerate(counts):
        for k in range(cnt):
            s0 = 1000 + (bi * 100 + k * 250)
            frag = seq1[s0 : s0 + 180]
            r1s.append(frag[:50])
            r2s.append(_rc(frag[-50:]))
            cbs.append(bcs[bi])
    p1 = _write_fastq(tmp_path / "r1.fq", r1s, gz=False)
    p2 = _write_fastq(tmp_path / "r2.fq", r2s, gz=False)
    pc = _write_fastq(tmp_path / "cb.fq", cbs, gz=False)

    model = intaglio.Intaglio(device="cpu")
    ds = model.from_fastqs(p1, p2, idx_p, cb=pc, whitelist=wl_p, min_frags_per_cell=5, min_leaf_count=1, threads=2)
    assert len(ds.barcodes) == 2
    assert ds.X_leaf.shape[0] == 2
    from intaglio.fragments import read_chrom_shard
    sh_a = read_chrom_shard(ds.shard_dir, 0, len(ds.chroms), memmap=False)
    assert sh_a.shape[0] == 24
    assert int(sh_a[:, 2].min()) == 0 and int(sh_a[:, 2].max()) == 1


def test_v0153_r2_hostile_binary_headers_c_abi_and_short_qual(tmp_path: Path):
    """Mutant-proof R2 regression test for B1 (corrupt .iidx/.iwl + null C ABI), B2 (mismatched lanes),
    B3 (short qual on ambiguous 1-bp CB), B6 (leaf_gc huge bin_id wrap + tandem-repeat exact_ties),
    and passthrough read-order tie-break invariance."""
    import ctypes, struct
    from intaglio._native import get_native_lib

    rng = np.random.default_rng(15320)
    fa, seqs = _make_synth_genome(tmp_path, seed=15320)
    idx_p = tmp_path / "good.iidx"
    intaglio.build_index(fa, idx_p, threads=2)
    raw_idx = bytearray(idx_p.read_bytes())

    # B1a: Corrupt true packed IndexFileHeader fields: off_contigs (104), bucket_bits > 2*k (28), s -> k-s+1 > 16 (20), misaligned off_entries (136)!
    for tag, off, fmt, val in [
        ("bad_off_contigs", 104, "<Q", 0x7FFFFFFF),
        ("bad_bucket_bits", 28, "<I", 40),
        ("bad_s_zero", 20, "<I", 0),
        ("misaligned_entries", 136, "<Q", struct.unpack_from("<Q", raw_idx, 136)[0] + 3),
    ]:
        bad = bytearray(raw_idx)
        struct.pack_into(fmt, bad, off, val)
        bp = tmp_path / f"{tag}.iidx"
        bp.write_bytes(bad)
        with pytest.raises(RuntimeError):
            intaglio.inspect_index(bp)

    # B1b: Corrupt IWL1 varint (12 bytes of 0x80) -> clean RuntimeError, ZERO shift UB!
    bad_iwl = tmp_path / "bad.iwl"
    bad_iwl.write_bytes(b"IWL1" + struct.pack("<II", 16, 1) + b"\x80" * 12)
    cb_dummy = _write_fastq(tmp_path / "cb_dummy.fq", ["ACGTACGTACGTACGT"] * 20, gz=False)
    with pytest.raises(RuntimeError):
        intaglio.detect_chemistry(cb_dummy, whitelist=bad_iwl)

    # B1c: Null pointer C ABI -> clean error, ZERO UBSan/SIGSEGV!
    lib = get_native_lib()
    err = ctypes.create_string_buffer(512)
    assert not lib.intaglio_aligner_inspect_index(None, err)
    assert err.value

    # B2: Mismatched r1/r2 lane counts -> clean ValueError (zero split_nul_list heap overflow!)
    p1 = _write_fastq(tmp_path / "m1.fq", ["A" * 50], gz=False)
    p2 = _write_fastq(tmp_path / "m2.fq", ["T" * 50], gz=False)
    with pytest.raises(ValueError, match="equal lane counts"):
        intaglio.align_fastqs([p1, p1, p1], [p2], idx_p)

    # B3: Short qual string (< seq len) on 36-bp CB with >=2 1-bp Hamming neighbors -> zero ASan heap-buffer-overflow!
    wl_amb = tmp_path / "wl_amb.txt"
    wl_amb.write_text("ACGTACGTACGTACGA\nACGTACGTACGTACGC\n")
    r1_s, r2_s = _simulate_atac_pair(seqs["chr1"], 2000, 2180, 50, rng)
    r1_q = _write_fastq(tmp_path / "q_r1.fq", [r1_s] * 30, gz=False)
    r2_q = _write_fastq(tmp_path / "q_r2.fq", [r2_s] * 30, gz=False)
    cb_seqs = ["T" * 20 + "ACGTACGTACGTACGA"] * 20 + ["T" * 20 + "ACGTACGTACGTACGT"] * 10
    cb_quals = ["I" * 36] * 20 + ["I" * 18] * 10
    cb_q = _write_fastq(tmp_path / "q_cb.fq", cb_seqs, quals=cb_quals, gz=False)
    m_q = intaglio.align_fastqs(r1_q, r2_q, idx_p, cb=cb_q, whitelist=wl_amb, threads=2)
    assert m_q["unique_fragments"] >= 1

    # B6a: intaglio_aligner_leaf_gc huge bin_id (1 << 62) must NOT wrap modulo 2^64 to bin 0!
    bins = np.array([0, 1, 1 << 62], dtype=np.int64)
    out_gc = np.empty(3, dtype=np.float32)
    rc = lib.intaglio_aligner_leaf_gc(
        str(idx_p).encode("utf-8"), ctypes.c_int32(0),
        bins.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ctypes.c_int64(3),
        ctypes.c_int32(256), out_gc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), err,
    )
    assert rc == 0 and float(out_gc[2]) == 0.5

    # B6b: Unique locus with 25-bp local tandem repeat (2 raw_cands within +-50bp merging into 1 locus)
    #      must NOT be dropped by exact_ties at min_mapq=30!
    unit = "ACGTCTAGGAACTTGCATCGGTTCA"  # 25 bp
    flank_l = "".join(np.array(list("ACGT"))[rng.integers(0, 4, 2000)])
    flank_r = "".join(np.array(list("ACGT"))[rng.integers(0, 4, 2000)])
    tseq = flank_l + unit * 4 + flank_r
    tfa = tmp_path / "tandem.fa"
    tfa.write_text(f">chr1\n{tseq}\n")
    tidx = tmp_path / "tandem.iidx"
    intaglio.build_index(tfa, tidx, threads=1)
    frag_t = tseq[2000 : 2100]  # both mates sit directly on the 25-bp tandem repeat -> 2 overlapping raw_cands!
    tr1 = _write_fastq(tmp_path / "tr1.fq", [frag_t[:50]], gz=False)
    tr2 = _write_fastq(tmp_path / "tr2.fq", [_rc(frag_t[-50:])], gz=False)
    mt0 = intaglio.align_fastqs(tr1, tr2, tidx, min_mapq=0, threads=1)
    mt30 = intaglio.align_fastqs(tr1, tr2, tidx, min_mapq=30, threads=1)
    assert mt0["unique_fragments"] == 1 and mt30["unique_fragments"] == 1

    # Polish: Passthrough read-order shuffle tie-break must be 100% bit-exact!
    pr1 = _write_fastq(tmp_path / "p_r1.fq", [r1_s, r1_s], gz=False)
    pr2 = _write_fastq(tmp_path / "p_r2.fq", [r2_s, r2_s], gz=False)
    pcb1 = _write_fastq(tmp_path / "p_cb1.fq", ["CUSTOMBC00000002", "CUSTOMBC00000001"], gz=False)
    pcb2 = _write_fastq(tmp_path / "p_cb2.fq", ["CUSTOMBC00000001", "CUSTOMBC00000002"], gz=False)
    po1, po2 = tmp_path / "po1.tsv", tmp_path / "po2.tsv"
    intaglio.align_fastqs(pr1, pr2, idx_p, cb=pcb1, whitelist=None, out_fragments=po1, threads=1)
    intaglio.align_fastqs(pr1, pr2, idx_p, cb=pcb2, whitelist=None, out_fragments=po2, threads=1)
    assert po1.read_bytes() == po2.read_bytes()


def test_v0154_calibrated_mapq_repeat_paralog_and_strict_50_60_separation(tmp_path: Path):
    """Mutant-proof v0.15.4 MAPQ calibration test (FAILS on v0.15.3 f5a5ec10, PASSES on v0.15.4!):
    1) A 2-copy paralog differing by 3 edits (delta=3) must differentiate min_mapq=50 (kept, MAPQ=56)
       from min_mapq=60 (filtered), closing v0.15.3's 50..60 dead zone!
    2) A 12-copy repeat where a read carries 2 edits and triggers truncated single-mate rescue
       must NOT receive bogus MAPQ >= 30!"""
    rng = np.random.default_rng(15401)
    bases = np.array(list("ACGT"))
    def rand_seq(n: int) -> str:
        return "".join(bases[rng.integers(0, 4, n)])

    # Part A: 2-copy paralog differing by 3 single-base SNPs (positions 10, 25, 160 in a 200-bp block)
    blk_a = list(rand_seq(200))
    blk_b = list(blk_a)
    for pos in (10, 25, 160):
        blk_b[pos] = "ACGT"[("ACGT".index(blk_b[pos]) + 1) % 4]
    seq_a, seq_b = "".join(blk_a), "".join(blk_b)

    # Part B: Diverged 12-copy repeat where copies #1..#5 carry 5 SNPs in the R1 window so ONLY copy #0
    #         passes mate-rescue within RESCUE_CAP=6 (n_pairs == 1!), while copies #6..#11 sit unexamined beyond RESCUE_CAP=6!
    #         Proves M_unseen is strictly required: without M_unseen, n_pairs == 1 gives bogus MAPQ=60 (m_rep30 == 1)!
    rep = rand_seq(220)
    rep_div = list(rep)
    for pos in (4, 12, 20, 28, 36):
        rep_div[pos] = "ACGT"[("ACGT".index(rep_div[pos]) + 2) % 4]
    rep_div_s = "".join(rep_div)
    parts = [rand_seq(1500), seq_a, rand_seq(1500), seq_b, rand_seq(1500)]
    for ci in range(12):
        parts.append(rep_div_s if 1 <= ci <= 5 else rep)
        parts.append(rand_seq(1200))
    genome = "".join(parts)
    fa = tmp_path / "mapq_cal.fa"
    fa.write_text(f">chr1\n{genome}\n")
    idx_p = tmp_path / "mapq_cal.iidx"
    intaglio.build_index(fa, idx_p, threads=2)

    # Test A: Read from paralog A (ed=0 at A, ed=3 at B -> delta=3 -> MAPQ=56, closing v0.15.3's 50..60 dead zone!)
    r1_a = _write_fastq(tmp_path / "pa_r1.fq", [seq_a[:50]], gz=False)
    r2_a = _write_fastq(tmp_path / "pa_r2.fq", [_rc(seq_a[-50:])], gz=False)
    m50 = intaglio.align_fastqs(r1_a, r2_a, idx_p, min_mapq=50, threads=1)
    m60 = intaglio.align_fastqs(r1_a, r2_a, idx_p, min_mapq=60, threads=1)
    assert m50["unique_fragments"] == 1 and m60["unique_fragments"] == 0

    # Test B: 3 SNPs in R1 leaving an intact 15-bp rescue 11-mer [21..36] -> R1 fails seeding, R2 rescues copy #0 ONLY
    #         (ed=3 <= max_ed=4, copies #1..#5 fail ed>4, copies #6..#11 unexamined beyond RESCUE_CAP=6):
    #         MUST map at min_mapq=0 (m_rep0 == 1) and MUST be filtered at min_mapq=30 (m_rep30 == 0) via M_unseen!
    mut_r1 = list(rep[:50])
    for pos in (6, 18, 42):
        mut_r1[pos] = "ACGT"[("ACGT".index(mut_r1[pos]) + 1) % 4]
    r1_b = _write_fastq(tmp_path / "pb_r1.fq", ["".join(mut_r1)], gz=False)
    r2_b = _write_fastq(tmp_path / "pb_r2.fq", [_rc(rep[-50:])], gz=False)
    m_rep0 = intaglio.align_fastqs(r1_b, r2_b, idx_p, min_mapq=0, threads=1)
    m_rep30 = intaglio.align_fastqs(r1_b, r2_b, idx_p, min_mapq=30, threads=1)
    assert m_rep0["unique_fragments"] == 1 and m_rep30["unique_fragments"] == 0


def test_v0154_merkle_provenance_fast_deterministic_move_invariant_and_sensitive(tmp_path: Path):
    """Reactive Merkle stack provenance: <50 ms overhead, threads=1 == threads=4,
    directory/filename-move invariant, preserved on from_fastqs() dataset, and 1-fragment sensitive."""
    import shutil, time
    rng = np.random.default_rng(15402)
    fa, seqs = _make_synth_genome(tmp_path, seed=15402)
    idx_a = tmp_path / "dir_a" / "ref_a.iidx"
    idx_a.parent.mkdir()
    intaglio.build_index(fa, idx_a, threads=2)

    r1s, r2s = [], []
    for i in range(60):
        st = int(rng.integers(2000, 20000))
        r1, r2 = _simulate_atac_pair(seqs["chr1"], st, st + 150, 50, rng)
        r1s.append(r1); r2s.append(r2)
    p1_a = _write_fastq(tmp_path / "dir_a" / "laneA_R1.fq.gz", r1s, gz=True)
    p2_a = _write_fastq(tmp_path / "dir_a" / "laneA_R2.fq.gz", r2s, gz=True)

    t0 = time.perf_counter()
    m1 = intaglio.align_fastqs(p1_a, p2_a, idx_a, threads=1)
    m4 = intaglio.align_fastqs(p1_a, p2_a, idx_a, threads=4)
    p1 = m1["provenance"]; p4 = m4["provenance"]
    for k in ("schema_version", "tool_version", "index_sha256", "chemistry_spec_sha256",
              "input_fastqs_fingerprint", "output_summary_sha256", "provenance_sha256"):
        assert k in p1
    assert p1["schema_version"] == "1" and p1["tool_version"] == intaglio.__version__
    assert p1["provenance_sha256"] == p4["provenance_sha256"]

    # Directory/filename move invariance
    dir_b = tmp_path / "moved_dir_b"; dir_b.mkdir()
    idx_b = dir_b / "renamed_idx.iidx"; shutil.copy2(idx_a, idx_b)
    p1_b = dir_b / "other_1.fq.gz"; shutil.copy2(p1_a, p1_b)
    p2_b = dir_b / "other_2.fq.gz"; shutil.copy2(p2_a, p2_b)
    mb = intaglio.align_fastqs(p1_b, p2_b, idx_b, threads=2)
    assert mb["provenance"]["provenance_sha256"] == p1["provenance_sha256"]

    # from_fastqs() carries identical provenance on dataset without altering fragments.tsv.gz
    frag_out = dir_b / "frags.tsv.gz"
    ds = intaglio.from_fastqs(p1_b, p2_b, idx_b, out_fragments=frag_out, exclude_organelle=False, min_leaf_count=1, threads=2)
    assert ds.provenance is not None
    assert ds.provenance["provenance_sha256"] == p1["provenance_sha256"]
    # Verify fragments.tsv.gz remains pure 5-column BED!
    with gzip.open(frag_out, "rt") as fh:
        first_line = fh.readline().rstrip("\n")
    assert len(first_line.split("\t")) == 5 and not first_line.startswith("#")

    # 1-fragment mutation sensitivity & <50 ms provenance helper speed
    from intaglio._provenance import build_alignment_provenance
    t_p0 = time.perf_counter()
    _ = build_alignment_provenance(
        tool_version=intaglio.__version__, index_path=idx_a,
        r1_paths=[p1_a], r2_paths=[p2_a], cb_paths=[], meta=m1,
    )
    assert (time.perf_counter() - t_p0) < 0.05
    p1_m = _write_fastq(dir_b / "mut_R1.fq.gz", r1s[:-1], gz=True)
    p2_m = _write_fastq(dir_b / "mut_R2.fq.gz", r2s[:-1], gz=True)
    mm = intaglio.align_fastqs(p1_m, p2_m, idx_b, threads=2)
    assert mm["provenance"]["output_summary_sha256"] != p1["output_summary_sha256"]
    assert mm["provenance"]["provenance_sha256"] != p1["provenance_sha256"]


def test_v0154_empty_fastq_and_empty_tile_buffer_safety(tmp_path: Path):
    """Empty FASTQ / zero-fragment aligner & empty-tile sparse matrix must not crash under ASan+UBSan."""
    import scipy.sparse as sp
    fa, _ = _make_synth_genome(tmp_path, seed=15403)
    idx_p = tmp_path / "empty.iidx"
    intaglio.build_index(fa, idx_p, threads=1)
    e1 = tmp_path / "e1.fq"; e1.write_text("")
    e2 = tmp_path / "e2.fq"; e2.write_text("")
    m = intaglio.align_fastqs(e1, e2, idx_p, threads=1)
    assert m["total_pairs"] == 0 and m["unique_fragments"] == 0 and "provenance" in m
    # Empty-tile / zero-count sparse matrix input handled cleanly (zero UB on empty numpy buffers)
    X_empty = sp.csr_matrix((10, 20), dtype=np.float32)
    ds_e = intaglio.from_tile_matrix(X_empty, ["chr1"] * 20, np.arange(20, dtype=np.int64) * 500, np.full(20, 500, dtype=np.int32), barcodes=[f"c{i}" for i in range(10)], min_leaf_count=0)
    assert ds_e.X_leaf.nnz == 0


def test_v0155_four_stream_sra_role_detection_and_strict_barcode_qc_provenance(tmp_path: Path):
    """Native 4-stream SRA support (I1 8-bp sample index + R1 + CB + R2 in arbitrary order),
    clean ValueError on ambiguous 4-genomic inputs, and strict_barcode_qc provenance sensitivity."""
    rng = np.random.default_rng(15510)
    fa, seqs = _make_synth_genome(tmp_path, seed=15510)
    idx_p = tmp_path / "sra4.iidx"
    intaglio.build_index(fa, idx_p, threads=2)

    wl_bcs = _load_wl_sample("737K-cratac-v1", 12)
    r1s, r2s, cbs, i1s = [], [], [], []
    for i in range(80):
        st = int(rng.integers(2000, 20000))
        r1, r2 = _simulate_atac_pair(seqs["chr1"], st, st + 160, 50, rng)
        r1s.append(r1); r2s.append(r2)
        cbs.append(_rc(wl_bcs[i % len(wl_bcs)]))
        i1s.append("AGTCACTG")  # 8-bp Illumina i7 sample index

    p_r1 = _write_fastq(tmp_path / "s_R1.fq.gz", r1s, gz=True)
    p_r2 = _write_fastq(tmp_path / "s_R2.fq.gz", r2s, gz=True)
    p_cb = _write_fastq(tmp_path / "s_I2.fq.gz", cbs, gz=True)
    p_i1 = _write_fastq(tmp_path / "s_I1.fq.gz", i1s, gz=True)

    # Arbitrary permutation of 4 SRA streams -> identifies R1, R2, CB and skips 8-bp I1!
    roles = intaglio.detect_stream_roles([p_cb, p_i1, p_r2, p_r1], idx_p)
    assert roles["cb"] == str(p_cb)
    assert roles["sample_index"] == str(p_i1)
    assert {roles["r1"], roles["r2"]} == {str(p_r1), str(p_r2)}

    # Blind align_fastqs() with 4 streams matches explicit 3-stream alignment bit-for-bit!
    o3 = tmp_path / "o3.tsv"; o4 = tmp_path / "o4.tsv"
    m3 = intaglio.align_fastqs(p_r1, p_r2, idx_p, cb=p_cb, out_fragments=o3, threads=2)
    m4 = intaglio.align_fastqs([p_i1, p_r1, p_cb, p_r2], None, idx_p, out_fragments=o4, threads=2)
    assert m4["unique_fragments"] == m3["unique_fragments"] and o4.read_bytes() == o3.read_bytes()

    # strict_barcode_qc flips chemistry_spec_sha256 & provenance_sha256!
    m_strict = intaglio.align_fastqs(p_r1, p_r2, idx_p, cb=p_cb, strict_barcode_qc=True, threads=2)
    assert m_strict["provenance"]["chemistry_spec_sha256"] != m3["provenance"]["chemistry_spec_sha256"]
    assert m_strict["provenance"]["provenance_sha256"] != m3["provenance"]["provenance_sha256"]

    # Ambiguous 4-stream input (four 50-bp genomic files) raises clean ValueError!
    with pytest.raises(ValueError, match="Ambiguous 4-stream"):
        intaglio.detect_stream_roles([p_r1, p_r2, p_r1, p_r2], idx_p)


def test_v0155_strict_barcode_qc_from_fastqs_otsu_2linker_and_binomial_dovetail(tmp_path: Path):
    """Verify v0.15.5 fixes: (1) from_fastqs() forwards strict_barcode_qc into provenance identically to align_fastqs(),
    (2) 1D Otsu recovers both linkers on asymmetric noisy 2-linker combinatorial CBs, and
    (3) 1-sigma Binomial dovetail recovers 3-mismatch 45-bp short-NFR overlaps."""
    fa, seqs = _make_synth_genome(tmp_path, seed=15520)
    idx_p = tmp_path / "r2.iidx"
    intaglio.build_index(fa, idx_p, threads=2)
    bcs = _load_wl_sample("atac_737K-arc-v1", 6)
    seq1 = seqs["chr1"]

    # 1. strict_barcode_qc provenance parity between align_fastqs() and from_fastqs()
    r1_p = tmp_path / "r1.fq"; r2_p = tmp_path / "r2.fq"; cb_p = tmp_path / "cb.fq"
    with open(r1_p, "w") as f1, open(r2_p, "w") as f2, open(cb_p, "w") as fc:
        for i in range(60):
            pos = 5000 + i * 250
            frag = seq1[pos : pos + 180]
            r1s, r2s = frag[:50], _rc(frag[-50:])
            bc = bcs[i % len(bcs)]
            f1.write(f"@p{i}\n{r1s}\n+\n{'I'*50}\n")
            f2.write(f"@p{i}\n{r2s}\n+\n{'I'*50}\n")
            fc.write(f"@p{i}\n{bc}\n+\n{'I'*16}\n")
    a_f = intaglio.align_fastqs(r1_p, r2_p, idx_p, cb=cb_p, out_fragments=tmp_path / "af.tsv", exclude_organelle=True, strict_barcode_qc=False, threads=2)
    a_t = intaglio.align_fastqs(r1_p, r2_p, idx_p, cb=cb_p, out_fragments=tmp_path / "at.tsv", exclude_organelle=True, strict_barcode_qc=True, threads=2)
    ds_f = intaglio.from_fastqs(r1_p, r2_p, idx_p, cb=cb_p, min_frags_per_cell=1, strict_barcode_qc=False, threads=2)
    ds_t = intaglio.from_fastqs(r1_p, r2_p, idx_p, cb=cb_p, min_frags_per_cell=1, strict_barcode_qc=True, threads=2)
    assert a_f["provenance"]["chemistry_spec_sha256"] != a_t["provenance"]["chemistry_spec_sha256"]
    assert ds_f.provenance["chemistry_spec_sha256"] == a_f["provenance"]["chemistry_spec_sha256"]
    assert ds_t.provenance["chemistry_spec_sha256"] == a_t["provenance"]["chemistry_spec_sha256"]
    assert ds_f.provenance["chemistry_spec_sha256"] != ds_t.provenance["chemistry_spec_sha256"]

    # 2. 1D Otsu asymmetric noisy 2-linker recovery (1% error on linker 1, 8% error on linker 2 -> both recovered!)
    rng = np.random.default_rng(15521)
    bases = np.array(list("ACGT"))
    lk1, lk2 = "CCGTA", "GTTAC"
    cb_otsu = tmp_path / "cb_otsu.fq"
    with open(cb_otsu, "w") as fc:
        for i in range(400):
            v1 = "".join(rng.choice(bases, 10))
            v2 = "".join(rng.choice(bases, 10))
            v3 = "".join(rng.choice(bases, 10))
            l1 = "".join(b if rng.random() > 0.01 else str(rng.choice(bases)) for b in lk1)
            l2 = "".join(b if rng.random() > 0.08 else str(rng.choice(bases)) for b in lk2)
            s = v1 + l1 + v2 + l2 + v3
            fc.write(f"@o{i}\n{s}\n+\n{'I'*len(s)}\n")
    chem = intaglio.detect_chemistry(cb_otsu)
    assert chem["mode"] == "combinatorial_delinked", f"Otsu missed noisy 2-linker CB: {chem}"
    assert chem["linker_spans"] == [[10, 15], [25, 30]], f"Expected 2 linkers [[10,15],[25,30]], got {chem['linker_spans']}"

    # 3. 1-sigma Binomial dovetail recovers d=45, mm=3 short-NFR overlap (fails under old d//16 = 2!)
    r1_dv = tmp_path / "r1_dv.fq"; r2_dv = tmp_path / "r2_dv.fq"
    frag45 = seq1[20_000 : 20_045]
    # Insert 3 substitutions in R2's 45-bp overlap (outside adapter tail) + Nextera 5-bp overhang
    rc45 = list(_rc(frag45))
    for mp in (2, 6, 10):
        rc45[mp] = "A" if rc45[mp] != "A" else "C"
    r1_s = frag45 + "CTGTC"  # 50 bp (45-bp frag + 5-bp adapter)
    r2_s = "".join(rc45) + "GACAG"  # 50 bp (3 mismatches in 45-bp dovetail overlap!)
    with open(r1_dv, "w") as f1, open(r2_dv, "w") as f2:
        f1.write(f"@dv0\n{r1_s}\n+\n{'I'*50}\n")
        f2.write(f"@dv0\n{r2_s}\n+\n{'I'*50}\n")
    dv_out = tmp_path / "dv.tsv"
    res_dv = intaglio.align_fastqs(r1_dv, r2_dv, idx_p, out_fragments=dv_out, tn5_shift=False, min_mapq=30, threads=1)
    assert res_dv["unique_fragments"] == 1, f"1-sigma Binomial dovetail failed to recover d=45, mm=3 short-NFR pair: {res_dv}"
    row_dv = dv_out.read_text().strip().split("\t")
    assert int(row_dv[2]) - int(row_dv[1]) == 45, f"Expected trimmed 45-bp NFR fragment, got {row_dv}"
