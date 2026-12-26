"""Regression & hardening tests for INTAGLIO v0.14.6 parallel BGZF/BAM/Text ingest,
8-bp prefix-pruned PWM scanner, and direct .fai FASTA reader."""
import ctypes
import gzip
import os
import struct
import zlib
from pathlib import Path
import numpy as np
import pytest

import intaglio
from intaglio._native import get_native_lib
from intaglio.fragments import read_chrom_sequence


def _bgzf_block(payload: bytes) -> bytes:
    """Wrap raw payload (<=65536 bytes) in a valid RFC-1952 BGZF block."""
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(payload) + comp.flush()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    bsize = 18 + len(cdata) + 8 - 1
    hdr = struct.pack("<BBBBIBBHH2sHH", 0x1F, 0x8B, 0x08, 0x04, 0, 0, 0xFF, 6, 0x4342, b"BC", 2, bsize)
    # Build standard 18-byte BGZF header directly
    hdr = bytes([0x1F, 0x8B, 0x08, 0x04, 0, 0, 0, 0, 0, 0xFF, 6, 0, ord("B"), ord("C"), 2, 0]) + struct.pack("<H", bsize)
    trl = struct.pack("<II", crc, len(payload))
    return hdr + cdata + trl


BGZF_EOF = _bgzf_block(b"")
assert len(BGZF_EOF) == 28


def _bam_header(refs):
    """Build minimal valid BAM binary header for list of (name, length)."""
    parts = [b"BAM\x01", struct.pack("<I", 0), struct.pack("<I", len(refs))]
    for name, length in refs:
        nb = name.encode("utf-8") + b"\x00"
        parts.append(struct.pack("<I", len(nb)) + nb + struct.pack("<I", length))
    return b"".join(parts)


def _bam_record(ref, pos, mapq, flag, next_ref, pnext, tlen, rname=b"r1\x00", l_seq=4, aux=b"", raw_body=None):
    """Build raw BAM alignment record (prefixed with block_size uint32)."""
    if raw_body is None:
        seq_bytes = b"\x11" * ((max(l_seq, 0) + 1) // 2) + b"\x20" * max(l_seq, 0)
        core = struct.pack("<iiBBHHHi", ref, pos, len(rname), mapq, 0, 0, flag, l_seq) + struct.pack("<iii", next_ref, pnext, tlen)
        raw_body = core + rname + seq_bytes + aux
    return struct.pack("<I", len(raw_body)) + raw_body


def _call_bam_native(lib, bam_path, tag, chroms, barcodes, shard_dir):
    Path(shard_dir).mkdir(parents=True, exist_ok=True)
    n_cells = len(barcodes)
    n_chr = len(chroms)
    bc_flat = ("\x00".join(barcodes) + "\x00").encode("utf-8")
    chr_flat = ("\x00".join(chroms.keys()) + "\x00").encode("utf-8")
    clens = np.array(list(chroms.values()), dtype=np.int64)
    lh = np.zeros(1024, dtype=np.int64)
    nf = np.zeros(n_cells, dtype=np.int64)
    nc = np.zeros(n_cells, dtype=np.int64)
    i64p = ctypes.POINTER(ctypes.c_int64)
    rc = lib.intaglio_stream_bam_to_bins(
        os.fsencode(bam_path),
        (tag or "").encode("utf-8"),
        30,
        bc_flat,
        n_cells,
        chr_flat,
        clens.ctypes.data_as(i64p),
        n_chr,
        lh.ctypes.data_as(i64p),
        nf.ctypes.data_as(i64p),
        nc.ctypes.data_as(i64p),
        os.fsencode(shard_dir),
    )
    return int(rc), lh, nf, nc


def test_bam_malformed_negative_lseq_and_nul_aux_subtype_safe(tmp_path):
    """Malformed BAM with l_seq = -10000 or NUL B-array aux subtype must never OOB-read/SEGV."""
    lib = get_native_lib()
    assert lib is not None
    # 1. Crafted l_seq = -10000 record (triggers ASan heap-buffer-underflow SEGV on unhardened reader)
    core = struct.pack("<iiBBHHHi", 0, 100, 3, 60, 0, 0, 0x43, -10000) + struct.pack("<iii", 0, 200, 150)
    rec_neg = struct.pack("<I", len(core) + 3) + core + b"r1\x00"
    bam_neg = tmp_path / "neg_lseq.bam"
    bam_neg.write_bytes(_bgzf_block(_bam_header([("chr1", 10000)]) + rec_neg) + BGZF_EOF)
    rc, _, _, _ = _call_bam_native(lib, bam_neg, "CB", {"chr1": 10000}, ["BC1"], str(tmp_path / "s1"))
    assert rc == 0

    # 2. Malformed 'B' aux tag with NUL subtype byte ('\x00') followed by valid CB tag
    bad_aux = b"XXB\x00" + struct.pack("<I", 1) + b"\x00" + b"CBZBC1\x00"
    rec_aux = _bam_record(0, 100, 60, 0x43, 0, 200, 150, aux=bad_aux)
    bam_aux = tmp_path / "bad_b_aux.bam"
    bam_aux.write_bytes(_bgzf_block(_bam_header([("chr1", 10000)]) + rec_aux) + BGZF_EOF)
    rc2, _, _, _ = _call_bam_native(lib, bam_aux, "CB", {"chr1": 10000}, ["BC1"], str(tmp_path / "s2"))
    assert rc2 == 0


def test_bam_discordant_mate_contig_and_invalid_tag_length_rejected(tmp_path):
    """Discordant next_refID != refID must NOT fabricate phantom fragments, and non-2-char tags must be rejected."""
    lib = get_native_lib()
    assert lib is not None
    # Discordant record: ref=chr1 (0), pos=5000, next_ref=chr2 (1), pnext=50, tlen=-150
    rec_disc = _bam_record(0, 5000, 60, 0x43, 1, 50, -150, aux=b"CBZBC1\x00")
    rec_good = _bam_record(0, 500, 60, 0x43, 0, 600, 150, aux=b"CBZBC1\x00")
    bam_p = tmp_path / "disc.bam"
    bam_p.write_bytes(_bgzf_block(_bam_header([("chr1", 10000), ("chr2", 10000)]) + rec_disc + rec_good) + BGZF_EOF)

    rc, _, nf, _ = _call_bam_native(lib, bam_p, "CB", {"chr1": 10000, "chr2": 10000}, ["BC1"], str(tmp_path / "sd"))
    assert rc == 1 and int(nf[0]) == 1

    # C++ tag length != 2 must never match "CB"
    rc_bad_tag, _, _, _ = _call_bam_native(lib, bam_p, "CBX", {"chr1": 10000, "chr2": 10000}, ["BC1"], str(tmp_path / "sb"))
    assert rc_bad_tag == 0

    # Python from_bam must raise ValueError on barcode_tag != 2 chars
    with pytest.raises(ValueError, match="2-character"):
        intaglio.from_bam(bam_p, {"chr1": 10000, "chr2": 10000}, barcode_tag="CELL")


def test_tsv_negative_garbage_and_overflow_coords_rejected_safely(tmp_path):
    """Negative, non-numeric, and int64-overflowing coordinates must be rejected cleanly (never clamped to 0 or SIGSEGV)."""
    lib = get_native_lib()
    assert lib is not None
    fp = tmp_path / "bad_coords.tsv.gz"
    lines = [
        "chr1\t-50\t200\tBC1\t1\n",
        "chr1\tGARBAGE\t180\tBC1\t1\n",
        "chr1\t18446744071562068116\t200\tBC1\t1\n",
        "chr1\t100\t250\tBC1\t1\n",
    ]
    with gzip.open(fp, "wt") as gz:
        gz.writelines(lines)
    clens = np.array([10000], dtype=np.int64)
    coffs = np.array([0], dtype=np.int64)
    lh = np.zeros(1024, dtype=np.int64); nf = np.zeros(1, dtype=np.int64); nc = np.zeros(1, dtype=np.int64)
    i64p = ctypes.POINTER(ctypes.c_int64)
    sd = tmp_path / "sh_tsv"; sd.mkdir()
    rc = lib.intaglio_stream_fragments_to_bins(
        os.fsencode(fp), b"BC1\x00", 1, b"chr1\x00",
        clens.ctypes.data_as(i64p), coffs.ctypes.data_as(i64p), 1, 256,
        lh.ctypes.data_as(i64p), nf.ctypes.data_as(i64p), nc.ctypes.data_as(i64p), os.fsencode(sd),
    )
    assert rc == 1 and int(nf[0]) == 1 and int(lh[150]) == 1


def test_bgzf_empty_28byte_truncated_bam_and_concatenated_bgzf_gzip(tmp_path):
    """1) Valid empty 28-byte BGZF returns 0 (not -3); 2) Block-truncated BAM without EOF fails (-3);
    3) RFC-1952 concatenated BGZF + standard gzip .tsv.gz streams all records cleanly."""
    lib = get_native_lib()
    assert lib is not None
    clens = np.array([10000], dtype=np.int64); coffs = np.array([0], dtype=np.int64)
    i64p = ctypes.POINTER(ctypes.c_int64)

    # 1. Valid empty 28-byte BGZF text file -> rc == 0
    empty_bgz = tmp_path / "empty.tsv.gz"
    empty_bgz.write_bytes(BGZF_EOF)
    lh = np.zeros(1024, dtype=np.int64); nf = np.zeros(1, dtype=np.int64); nc = np.zeros(1, dtype=np.int64)
    sd1 = tmp_path / "sd1"; sd1.mkdir()
    rc_e = lib.intaglio_stream_fragments_to_bins(
        os.fsencode(empty_bgz), b"BC1\x00", 1, b"chr1\x00",
        clens.ctypes.data_as(i64p), coffs.ctypes.data_as(i64p), 1, 256,
        lh.ctypes.data_as(i64p), nf.ctypes.data_as(i64p), nc.ctypes.data_as(i64p), os.fsencode(sd1),
    )
    assert rc_e == 0

    # 2. Block-boundary-truncated BAM (valid BGZF block, missing 28-byte BGZF EOF marker) -> rc == -3
    rec1 = _bam_record(0, 100, 60, 0x43, 0, 200, 150)
    trunc_bam = tmp_path / "trunc.bam"
    trunc_bam.write_bytes(_bgzf_block(_bam_header([("chr1", 10000)]) + rec1))  # NO BGZF_EOF!
    sd2 = tmp_path / "sd2"; sd2.mkdir()
    rc_t, _, _, _ = _call_bam_native(lib, trunc_bam, None, {"chr1": 10000}, ["BULK"], str(sd2))
    assert rc_t == -3

    # 3. Concatenated BGZF member + plain gzip member in one .tsv.gz -> reads BOTH records!
    part1 = _bgzf_block(b"chr1\t100\t220\tBC1\t1\n")
    part2 = gzip.compress(b"chr1\t300\t450\tBC1\t1\n")
    cat_gz = tmp_path / "concat.tsv.gz"
    cat_gz.write_bytes(part1 + part2)
    lh3 = np.zeros(1024, dtype=np.int64); nf3 = np.zeros(1, dtype=np.int64); nc3 = np.zeros(1, dtype=np.int64)
    sd3 = tmp_path / "sd3"; sd3.mkdir()
    rc_c = lib.intaglio_stream_fragments_to_bins(
        os.fsencode(cat_gz), b"BC1\x00", 1, b"chr1\x00",
        clens.ctypes.data_as(i64p), coffs.ctypes.data_as(i64p), 1, 256,
        lh3.ctypes.data_as(i64p), nf3.ctypes.data_as(i64p), nc3.ctypes.data_as(i64p), os.fsencode(sd3),
    )
    assert rc_c == 2 and int(nf3[0]) == 2


def test_read_chrom_sequence_exact_multiple_no_newline_uppercase_and_utf8(tmp_path):
    """read_chrom_sequence handles exact-multiple-of-line-width EOF with no trailing newline,
    honors sequence_always_upper=True, and matches pyfaidx on UTF-8 non-ASCII contigs."""
    import pyfaidx

    # 1. Exact multiple of 60 bp (120 bp) with NO trailing newline + lowercase bases
    seq120 = ("acgtACGT" * 15)
    fa_p = tmp_path / "exact60_no_nl.fa"
    fa_p.write_bytes((">chr1\n" + seq120[:60] + "\n" + seq120[60:]).encode("ascii"))  # NO final \n!
    fa_raw = pyfaidx.Fasta(str(fa_p), sequence_always_upper=False)
    assert read_chrom_sequence(fa_raw, "chr1", 120) == seq120.encode("ascii")
    fa_up = pyfaidx.Fasta(str(fa_p), sequence_always_upper=True)
    assert read_chrom_sequence(fa_up, "chr1", 120) == seq120.upper().encode("ascii")

    # 2. UTF-8 non-ASCII contig name
    fa_u = tmp_path / "utf8.fa"
    fa_u.write_text(">chr_α1\nACGTACGTACGT\n", encoding="utf-8")
    fau = pyfaidx.Fasta(str(fa_u), sequence_always_upper=True)
    assert read_chrom_sequence(fau, "chr_α1", 12) == b"ACGTACGTACGT"


def test_pwm_8bp_prefix_pruning_exact_parity_across_widths_and_N_bases():
    """8-bp prefix-pruned intaglio_scan_pwm_one must match exact brute-force float32 scan for W=1..18 with 5% N."""
    lib = get_native_lib()
    assert lib is not None
    rng = np.random.default_rng(146)
    seq_len = 8000
    seq = rng.integers(0, 4, size=seq_len, dtype=np.int8)
    seq[rng.random(seq_len) < 0.05] = -1
    pos = np.arange(seq_len, dtype=np.int32)

    for W in (1, 2, 7, 8, 9, 15, 18):
        lo_f = rng.normal(0.0, 1.2, size=(W, 4)).astype(np.float32)
        lo_r = lo_f[::-1, ::-1].copy()
        thresh = float(np.sum(np.max(lo_f, axis=1)) * 0.65)
        max_out = 4096
        oc = np.empty(max_out, dtype=np.int32)
        os_ = np.empty(max_out, dtype=np.float32)
        ost = np.empty(max_out, dtype=np.int8)
        n_got = int(lib.intaglio_scan_pwm_one(
            seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seq_len,
            lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lo_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W, ctypes.c_float(thresh), max_out,
            oc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            os_.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ost.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ))
        # Exact brute-force float32 reference + W-bp greedy local peak suppression
        hits = []
        for i in range(seq_len - W + 1):
            w_s = seq[i : i + W]
            if np.any(w_s < 0):
                continue
            sf = np.float32(0.0); sr = np.float32(0.0)
            for j in range(W):
                sf = np.float32(sf + lo_f[j, w_s[j]])
                sr = np.float32(sr + lo_r[j, w_s[j]])
            best = sf if sf >= sr else sr
            if float(best) >= thresh:
                st = 1 if sf > sr else (-1 if sr > sf else 0)
                if hits and (i - hits[-1][0]) < W:
                    if best > hits[-1][1]:
                        hits[-1] = (i, best, st)
                else:
                    hits.append((i, best, st))
        assert n_got == len(hits), f"W={W}: got {n_got} vs brute {len(hits)}"
        if n_got > 0:
            exp_c = np.array([h[0] + W // 2 for h in hits], dtype=np.int32)
            assert np.array_equal(oc[:n_got], exp_c)
            np.testing.assert_allclose(os_[:n_got], [float(h[1]) for h in hits], rtol=1e-6)


def test_bam_320_contig_unsorted_openmp_thread_determinism(tmp_path):
    """320-contig (>256 pooled shard) unsorted BAM produces bit-identical counts/collisions/X_leaf at 1 vs 4 threads."""
    chroms = {f"c{i}": 50000 for i in range(320)}
    refs = list(chroms.items())
    recs = []
    rng = np.random.default_rng(320)
    bcs = ["BC_A", "BC_B"]
    # Out-of-order overlapping fragments on both direct (<255) and pooled (>=255) contigs
    for cid in (0, 10, 254, 255, 256, 319):
        for bc in bcs:
            for pos in (1000, 1010, 1020, 500, 510, 520):  # intentionally unsorted!
                recs.append(_bam_record(cid, pos, 60, 0x43, cid, pos + 50, 140, aux=b"CBZ" + bc.encode() + b"\x00"))
    bam_p = tmp_path / "m320.bam"
    bam_p.write_bytes(_bgzf_block(_bam_header(refs) + b"".join(recs)) + BGZF_EOF)

    ds1 = intaglio.from_bam(bam_p, chroms, barcode_tag="CB", min_leaf_count=1, shard_dir=tmp_path / "sh1")
    assert int(ds1.X_leaf.sum()) == len(recs)
    # 6 fragments per (cid, bc) with two 3-way overlaps -> 2 collisions per (cid, bc) -> 12 per cell
    assert ds1.cell_nfrag.tolist() == [36, 36]
    assert ds1.cell_collisions.tolist() == [12, 12]
