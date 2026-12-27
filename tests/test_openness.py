"""Where is chromatin open: what a window holds against what closed DNA of the same sample shows (openness.py)."""
import gzip
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma

import intaglio
from intaglio import differential, openness
from intaglio.openness import CLASSES, K, Survey, Track, length_class, window_reach


def draw(rng, n, long_share):
    """Fragment lengths, the given share of them longer than a nucleosome core."""
    return np.where(rng.random(n) < long_share, rng.integers(150, 400, n), rng.integers(40, 140, n))


def around(rng, positions, n, long_share, spread=60):
    """``n`` fragments at each position, one end of each near it."""
    length, cut = draw(rng, n * len(positions), long_share), (np.repeat(positions, n) + rng.normal(0, spread, n * len(positions))).astype(int)
    start = np.where(rng.random(cut.size) < 0.5, cut, cut - length)
    return np.stack([start, start + length, np.zeros(start.size, dtype=int)], axis=1).astype(np.int32)


def background(rng, n, size=2_000_000, rate=None):
    """``n`` fragments of closed DNA, 55% of them long; ``rate`` is the relative rate of cuts at each base."""
    length = draw(rng, n, 0.55)
    cut = rng.integers(500, size - 500, n) if rate is None else np.searchsorted(np.cumsum(rate), rng.random(n) * rate.sum())
    start = np.where(rng.random(n) < 0.5, cut, cut - length + 1).clip(0, size - 450)
    return np.stack([start, start + length, np.zeros(n, dtype=int)], axis=1).astype(np.int32)


class Letters:
    """Genome held in memory."""

    def __init__(self, **chromosomes):
        self.of = {name: np.frombuffer(letters.encode(), dtype=np.uint8) for name, letters in chromosomes.items()}

    def read(self, chrom, start, end):
        letters, held = np.full(end - start, ord("N"), dtype=np.uint8), self.of[chrom]
        low, high = max(start, 0), min(end, held.size)
        letters[low - start:high - start] = held[low:high]
        return letters

    def copies(self, chrom, start, end):
        return np.ones(start.size)


def survey(*chromosomes, alpha=0.05, genome=None):
    return Survey([Track.of(name, size, fragments, window_reach(150)) for name, size, fragments in chromosomes], alpha, genome)


def called(result):
    return result.places[result.places["qvalue"] <= result.alpha]


def found(result, positions):
    """Which positions lie within one window of a place that is called."""
    p = called(result)
    return ((p["first"].to_numpy() - 3 <= positions[:, None] // 64) & (positions[:, None] // 64 <= p["end"].to_numpy() + 3)).any(axis=1)


POSITIONS = np.arange(10_000, 1_990_000, 10_000)


# ---- counting ----

@pytest.mark.parametrize("bins, fragments, reach", [(1, 5, 1), (7, 40, 3), (50, 300, 2), (400, 2000, 4)])
def test_window_counts_each_fragment_once(bins, fragments, reach):
    rng = np.random.default_rng(bins)
    first = rng.integers(0, bins, fragments)
    last = np.minimum(first + rng.integers(0, 14, fragments), bins - 1)
    cuts = openness._running_sum(np.bincount(first, minlength=bins) + np.bincount(last, minlength=bins))
    at = np.arange(bins)[:, None]
    assert np.array_equal(openness._touching(first, last, cuts, reach), ((abs(first - at) <= reach) | (abs(last - at) <= reach)).sum(axis=1))


@pytest.mark.parametrize("compiled", [True, False])
def test_lengths_of_the_fragments_that_windows_hold(compiled, monkeypatch):
    assert np.array_equal(length_class(np.array([1, 146, 147, 293, 294, 5000])), [0, 23, 24, 31, 32, CLASSES - 1])
    if not compiled:
        monkeypatch.setattr(openness, "get_native_lib", lambda: None)
    rng = np.random.default_rng(10)
    fragments = background(rng, 500, size=30_000)
    track = Track.of("chr1", 30_000, fragments, 2)
    first, last = (np.clip(at // 64, 0, track.count.size - 1) for at in (fragments[:, 0], fragments[:, 1] - 1))
    kind, row = length_class(fragments[:, 1] - fragments[:, 0]), np.where(rng.random(track.count.size) < 0.3, rng.integers(0, 4, track.count.size), -1).astype(np.int32)
    expected = np.zeros((4, CLASSES), dtype=np.int64)
    for at in np.flatnonzero(row >= 0):
        held = (abs(first - at) <= 2) | (abs(last - at) <= 2)
        expected[row[at]] += np.bincount(kind[held], minlength=CLASSES)
    assert np.array_equal(track.lengths(row, 4), expected)


def turned(fragments, size):
    """The same fragments, seen from the other strand."""
    return np.stack([size - fragments[:, 1], size - fragments[:, 0], fragments[:, 2]], axis=1)


@pytest.mark.parametrize("compiled", [True, False])
def test_windows_hold_the_same_on_both_strands(compiled, monkeypatch):
    if not compiled:
        monkeypatch.setattr(openness, "get_native_lib", lambda: None)
    fragments, size = background(np.random.default_rng(26), 3_000, size=64_000), 64_000
    fragments = np.concatenate([fragments, [[640, 704, 0], [640, 705, 0], [639, 704, 0], [0, 64, 0], [63_936, 64_000, 0]]])          # cuts at the edges of bins
    one, other = (Track.of("chr1", size, f, 2) for f in (fragments, turned(fragments, size)))
    row = np.random.default_rng(27).integers(-1, 5, one.count.size).astype(np.int32)
    assert np.array_equal(one.count, other.count[::-1]) and np.array_equal(one.lengths(row, 5), other.lengths(row[::-1].copy(), 5))
    assert np.array_equal(np.diff(one.cuts.astype(int)), np.diff(other.cuts.astype(int))[::-1])


def test_every_cut_is_found_once_stretch_by_stretch():
    fragments = background(np.random.default_rng(22), 2_000, size=60_000)
    track = Track.of("chr1", 60_000, fragments, 2)
    cuts = np.concatenate([low + track.cuts_between(low, low + 1_000, (4, -5)) for low in range(-1_000, 62_000, 1_000)])
    assert np.array_equal(np.sort(cuts), np.sort(np.concatenate([fragments[:, 0] + 4, fragments[:, 1] - 5])))


# ---- the sequence ----

def test_kmers_are_the_same_with_and_without_the_compiled_core(monkeypatch):
    rng = np.random.default_rng(11)
    letters = np.frombuffer(b"ACGTacgtNx", dtype=np.uint8)[rng.choice(10, 64 * 300 + K - 1, p=[0.2] * 4 + [0.0475] * 4 + [0.009, 0.001])]
    weight, value = rng.integers(0, 90, 300) * (rng.random(300) < 0.7), rng.integers(1, 10 ** 6, 4 ** K)
    cuts = rng.integers(0, 64 * 300, 5000).astype(np.int32)
    compiled = openness._count_kmers(letters, weight, cuts) + openness._sum_kmers(letters, value)
    monkeypatch.setattr(openness, "get_native_lib", lambda: None)
    plain = openness._count_kmers(letters, weight, cuts) + openness._sum_kmers(letters, value)
    assert all(np.array_equal(a, b) for a, b in zip(compiled, plain))
    assert compiled[0].sum() > 0 and compiled[3].max() == 64


def test_both_strands_count_together():
    number = lambda word: sum("ACGT".index(c) * 4 ** (K - 1 - i) for i, c in enumerate(word))
    alone = np.zeros(4 ** K, dtype=np.int64)
    alone[number("AACGTTG")] = 5
    both = openness._both_strands(alone)
    assert both[number("AACGTTG")] == both[number("CAACGTT")] == 5 and both.sum() == 10


@pytest.mark.parametrize("exponent, shape, level", [(2.0, 2.0, 0.2), (4.0, 2.0, 1.5), (0.0, 3.0, 6.0), (1.5, 20.0, 6.0)])
def test_exponent_is_found_among_windows_that_scatter(exponent, shape, level):
    rng = np.random.default_rng(12)
    expected, liked = level * np.exp(rng.normal(0, 0.3, 300_000)), rng.normal(0, 0.25, 300_000)
    count = rng.poisson(expected * np.exp(exponent * liked - 0.4) * rng.gamma(shape, 1 / shape, expected.size))
    windows = openness._kinds_of_windows(count, expected, liked)
    assert windows[0].size < 0.3 * count.size and windows[3].sum() == count.size
    assert abs(openness._exponent_of_liking(*windows) - exponent) < 0.08


def test_exponent_stays_finite_when_hardly_any_fragment_is_seen():
    """The only fragments of closed windows lie where the enzyme likes the sequence best: no exponent would be high enough."""
    liked = np.linspace(-0.5, 0.5, 101)
    count = np.where(liked == liked.max(), 3.0, 0.0)
    exponent = openness._exponent_of_liking(count, np.full(101, 0.2), liked, np.ones(101))
    assert np.isfinite(exponent) and exponent > 1.0


def test_places_that_the_enzyme_likes_are_not_open():
    """Every 10 kb the sequence draws five times as many cuts; between them there are open places of the same size."""
    rng = np.random.default_rng(13)
    letters = rng.choice(list("ACGT"), 2_000_000, p=[0.3, 0.2, 0.2, 0.3])
    for x in POSITIONS:
        letters[x - 200:x + 200] = rng.choice(list("ACGT"), 400, p=[0.15, 0.35, 0.35, 0.15])
    strong = np.convolve(np.isin(letters, ["C", "G"]), np.ones(K), mode="same")
    fragments = background(rng, 60_000, rate=np.exp(0.8 * strong))
    opened = POSITIONS[:-1] + 5000
    fragments = np.concatenate([fragments, around(rng, opened, 60, 0.55)])
    genome = Letters(chr1="".join(letters))
    without, with_ = survey(("chr1", 2_000_000, fragments)), survey(("chr1", 2_000_000, fragments), genome=genome)
    assert found(without, POSITIONS).mean() > 0.8 and found(with_, POSITIONS).mean() < 0.1
    assert found(with_, opened).mean() > 0.9


def test_places_are_the_same_on_both_strands():
    """What closed DNA holds is learned from other windows when a chromosome is read from its other end; that may move no more than a few places."""
    rng, size = np.random.default_rng(28), 2_000_000 // 64 * 64
    letters = "".join(rng.choice(list("ACGT"), size))
    fragments = np.concatenate([background(rng, 60_000, size=size), around(rng, POSITIONS, 25, 0.2)])
    one = called(survey(("chr1", size, fragments), genome=Letters(chr1=letters)))
    other = called(survey(("chr1", size, turned(fragments, size)), genome=Letters(chr1=letters.translate(str.maketrans("ACGT", "TGCA"))[::-1])))
    bins = size // 64
    here, there = set(zip(one["first"], one["end"])), set(zip(bins - other["end"], bins - other["first"]))
    assert len(here) > 150 and len(here & there) >= 0.97 * len(here | there)


# ---- scatter ----

@pytest.mark.parametrize("shape", [3.0, 0.5])
@pytest.mark.parametrize("fragments", [20_000, 200_000, 1_000_000])
def test_closed_dna_that_scatters_more_than_chance_holds_nothing_open(fragments, shape):
    calls = 0
    for seed in (14, 15, 16):
        rng = np.random.default_rng(seed)
        rate = np.repeat(rng.gamma(shape, 1 / shape, 4000), 500)
        calls += len(called(survey(("chr1", 2_000_000, background(rng, fragments, rate=rate)))))
    assert calls <= 2


def test_scatter_is_that_of_windows_that_can_be_mapped():
    """A quarter of the windows holds little since few of its reads have one place only; how much a closed window may hold is not told by them."""
    rng = np.random.default_rng(30)
    rate = rng.gamma(8.0, 5 / 8.0, 200_000)
    rate[::4] *= 0.1
    count, expected, _, times = openness._kinds_of_windows(rng.poisson(rate).astype(float), np.full(rate.size, 5.0), np.zeros(rate.size))
    assert openness._shape_of_scatter(count, expected, times) == pytest.approx(8.0, rel=0.15)


@pytest.mark.parametrize("fragments", [20_000, 200_000, 1_000_000])
def test_even_dna_holds_nothing_open(fragments):
    assert len(called(survey(("chr1", 2_000_000, background(np.random.default_rng(15), fragments))))) <= 1


@pytest.mark.parametrize("fold, fragments", [(3.0, 600_000), (10.0, 60_000), (10.0, 600_000)])
def test_a_step_of_the_copy_number_is_no_place(fold, fragments):
    rng = np.random.default_rng(19)
    rate = np.ones(2_000_000)
    rate[700_123:1_300_000] = fold
    closed = background(rng, fragments, rate=rate)
    assert len(called(survey(("chr1", 2_000_000, closed)))) <= 1
    n = int(8 * fold * fragments * 320 / rate.sum())                    # five times what the higher side holds, right beside its edges
    result = survey(("chr1", 2_000_000, np.concatenate([closed, around(rng, np.array([702_500, 1_297_500]), n, 0.55)])))
    assert found(result, np.array([702_500, 1_297_500])).all()


# ---- edges ----

def test_density_is_what_its_definition_says():
    """The largest blocks around a bin, then block after block how much denser the half with the bin is; the mean over all blocks that hold the bin."""
    rng, size, evenness = np.random.default_rng(20), 260, [3.0, 1.5, 8.0, 0.7, 2.0, 5.0, 0.2]
    result = survey(("chr1", size * 64, background(rng, 500, size=size * 64)))
    fragments = np.pad(np.diff(result.tracks[0].cuts.astype(int)) / 2, 128)
    surroundings = np.fmax(result.around[0].astype(float), result.typical) * result.per_bin / result.typical

    def share(shape, block, x):
        """How much denser than its block the half is that holds bin x."""
        half = block.size // 2
        own = block[:half] if x < half else block[half:]
        return digamma(shape + own.sum()) - digamma(2 * shape + block.sum()) + np.log(2)

    for x in (0, 3, 100, 131, 259):
        at = x + 128
        expected = np.mean([np.log1p(fragments[a:a + 128].sum()) for a in range(at - 127, at + 1)]) - np.log1p(128 * surroundings[x])
        for shape, half in zip(evenness, 2 ** np.arange(7)):
            expected += np.mean([share(shape, fragments[a:a + 2 * half], at - a) for a in range(at - 2 * half + 1, at + 1)])
        assert result._density(0, evenness)[x] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("shape, half", [(0.5, 1), (0.5, 8), (4.0, 1), (4.0, 4)])
def test_evenness_of_blocks_is_found(shape, half):
    """If the rates of the bins follow a gamma distribution, the halves of a block share it by a beta distribution whose shape is that of all their bins together."""
    rng = np.random.default_rng(21)
    cuts = 2 * rng.poisson(rng.gamma(shape, 10.0, 50_000))                         # two for each fragment
    result = Survey.__new__(Survey)
    result.tracks = [Track("chr1", cuts.size * 64, 2, None, None, 0, openness._running_sum(cuts), cuts)]
    places = pd.DataFrame({"track": 0, "first": np.arange(0, cuts.size, 50), "end": np.arange(20, cuts.size + 20, 50)})
    assert result._evenness_of_blocks([places], half) == pytest.approx(shape * half, rel=0.1)


# ---- lengths ----

def test_open_places_are_called_and_short_fragments_say_more():
    rng = np.random.default_rng(16)
    short, long = POSITIONS[::2], POSITIONS[1::2]
    fragments = np.concatenate([background(rng, 100_000), around(rng, short, 60, 0.1), around(rng, long, 60, 0.55)])
    result = survey(("chr1", 2_000_000, fragments))
    assert found(result, POSITIONS).mean() > 0.98 and len(called(result)) < 1.05 * POSITIONS.size
    p = called(result).assign(at=lambda q: np.rint((q["best"] * 64 + 32) / 10_000).astype(int) - 1)
    said = p["strength"] - openness._strength(p["count"], p["expected"])
    assert said[p["at"] % 2 == 0].mean() > said[p["at"] % 2 == 1].mean() + 3.0


def test_lengths_that_are_the_same_everywhere_say_nothing():
    rng = np.random.default_rng(17)
    fragments = np.concatenate([background(rng, 100_000), around(rng, POSITIONS, 60, 0.55)])
    fragments[:, 1] = fragments[:, 0] + 100
    p = survey(("chr1", 2_000_000, fragments)).places
    assert np.allclose(p["strength"], openness._strength(p["count"], p["expected"]), rtol=0.02)


# ---- what must not matter ----

def test_order_of_chromosomes_and_fragments_does_not_matter():
    rng = np.random.default_rng(5)
    letters = {f"chr{i}": "".join(rng.choice(list("ACGT"), 700_000)) for i in range(4)}
    parts = [(c, 700_000, np.concatenate([background(rng, 35_000, 700_000), around(rng, np.arange(10_000, 690_000, 10_000), 40, 0.2)])) for c in letters]
    a = survey(*parts, genome=Letters(**letters))
    b = survey(*[(c, size, rng.permutation(f)) for c, size, f in parts[::-1]], genome=Letters(**letters))
    key = ["chrom", "first", "end", "qvalue", "expected", "strength"]
    evenness = [[s._evenness_of_blocks([p for _, p in s.places.groupby("track")], half) for half in (1, 2, 4, 8, 16, 32, 64)] for s in (a, b)]
    assert evenness[0] == evenness[1]
    a, b = (s.places.assign(chrom=[s.tracks[i].chrom for i in s.places["track"]])[key].sort_values(key[:2], ignore_index=True) for s in (a, b))
    assert a.equals(b)


def test_mitochondria_change_nothing_elsewhere():
    rng = np.random.default_rng(6)
    nuclear = np.concatenate([background(rng, 100_000), around(rng, POSITIONS, 60, 0.45)])
    start = rng.integers(0, 15_000, 2 * len(nuclear))
    mitochondria = np.stack([start, start + draw(rng, start.size, 0.1), np.zeros(start.size, dtype=int)], axis=1).astype(np.int32)
    alone, mixed = survey(("chr1", 2_000_000, nuclear)), survey(("chr1", 2_000_000, nuclear), ("chrM", 16_569, mitochondria))
    assert (found(mixed, POSITIONS) == found(alone, POSITIONS)).mean() > 0.98 and found(alone, POSITIONS).mean() > 0.95


def test_a_contig_without_chromatin_teaches_nothing():
    """A plastid holds three times as many fragments as all chromosomes, most of them long. What lengths say elsewhere stays the same."""
    rng, size, plastid = np.random.default_rng(6), 4_000_000, 190_000
    nuclear = np.concatenate([background(rng, 120_000, size=size), around(rng, np.arange(10_000, size - 10_000, 10_000), 40, 0.3)])
    start = rng.integers(0, plastid - 400, 3 * len(nuclear))
    more = np.stack([start, start + draw(rng, start.size, 0.8), np.zeros(start.size, dtype=int)], axis=1).astype(np.int32)
    alone, mixed = survey(("chr1", size, nuclear)), survey(("chr1", size, nuclear), ("chrC", plastid, more))
    assert np.abs(np.log(mixed.telling / alone.telling)).max() < 0.3


def test_small_and_empty_samples_are_no_trouble():
    rng = np.random.default_rng(18)
    for n, size in ((1, 100), (5, 1000), (300, 5000), (0, 50_000)):
        start = rng.integers(0, max(size - 80, 1), n)
        fragments = np.stack([start, start + 60, np.zeros(n, dtype=int)], axis=1).astype(np.int32)
        other = np.array([[10, 70, 0]], dtype=np.int32)
        result = survey(("a", size, fragments), ("b", 200, other), genome=Letters(a="ACGT" * (size // 4), b="N" * 200))
        assert result.places["qvalue"].between(0, 1).all()


def test_positions_that_lie_within_places():
    places = pd.DataFrame({"chrom": ["b", "a", "a"], "start": [64, 640, 128], "end": [192, 700, 256]})
    chrom, at = np.array(["a", "a", "a", "a", "a", "b", "b", "c"]), np.array([127, 128, 255, 256, 699, 191, 192, 130])
    assert openness.lies_within(places, chrom, at).tolist() == [False, True, True, False, True, True, False, False]
    assert not openness.lies_within(places[:0], chrom, at).any()


# ---- through the package ----

def write(path, fragments, chrom="chr1"):
    with gzip.open(path, "wt") as out:
        for start, end, _ in fragments[np.argsort(fragments[:, 0], kind="stable")]:
            out.write(f"{chrom}\t{start}\t{end}\tBULK\t1\n")
    return path


def elements(tmp_path, name, fragments, size=2_000_000, **ingest):
    data = intaglio.ingest_fragments(write(tmp_path / f"{name}.tsv.gz", fragments), ["BULK"], {"chr1": size}, shard_dir=tmp_path / name, **ingest)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return intaglio.call_accessible_elements(data)


def test_elements_have_the_width_of_the_site_at_any_depth(tmp_path):
    rng = np.random.default_rng(7)
    fragments = np.concatenate([background(rng, 400_000), around(rng, POSITIONS, 400, 0.2)])
    deep, shallow = elements(tmp_path, "deep", fragments), elements(tmp_path, "shallow", fragments[rng.random(len(fragments)) < 0.1])
    deep, shallow = deep[deep.significant], shallow[shallow.significant]
    assert len(deep) >= 190 and len(shallow) >= 190
    assert abs(deep.width_bp.mean() / shallow.width_bp.mean() - 1) < 0.15


def test_each_group_of_cells_has_its_own_places(tmp_path):
    """Also when they are asked for in turns, and when an earlier answer was changed by hand."""
    rng = np.random.default_rng(18)
    fragments = np.concatenate([background(rng, 40_000), around(rng, POSITIONS[::2], 40, 0.2), background(rng, 40_000), around(rng, POSITIONS[1::2], 40, 0.2)])
    cell = np.repeat(["A", "B"], len(fragments) // 2)
    with gzip.open(tmp_path / "two.tsv.gz", "wt") as out:
        for k in np.argsort(fragments[:, 0], kind="stable"):
            out.write(f"chr1\t{fragments[k, 0]}\t{fragments[k, 1]}\t{cell[k]}\t1\n")
    data = intaglio.ingest_fragments(tmp_path / "two.tsv.gz", ["A", "B"], {"chr1": 2_000_000}, shard_dir=tmp_path / "two")

    def held(mask):
        p = intaglio.call_accessible_elements(data, mask)
        answer = openness.lies_within(p[p.significant], np.full(POSITIONS.size, "chr1"), POSITIONS)
        p["start"], p["significant"] = 0, True
        return answer

    first, second = np.array([True, False]), np.array([False, True])
    for mask, own in ((first, 0), (first, 0), (second, 1), (first, 0)):
        answer = held(mask)
        assert answer[own::2].mean() > 0.95 and answer[1 - own::2].mean() < 0.05
    assert held(None).mean() > 0.95
    assert len(intaglio.call_accessible_elements(data, np.array([False, False]))) == 0


@pytest.mark.parametrize("compiled", [True, False])
def test_copies_of_a_tandem_repeat(compiled, tmp_path, monkeypatch):
    """Ten copies in a row count ten times, on either strand; unknown bases and the end of the sequence are no trouble."""
    if not compiled:
        monkeypatch.setattr(differential, "get_native_lib", lambda: None)
    rng = np.random.default_rng(23)
    unique = ["".join(rng.choice(list("ACGT"), n)) for n in (3_000, 40, 3_000)]
    letters = unique[0] + 10 * unique[1] + "N" * 400 + unique[2]
    other = letters.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    (tmp_path / "strands.fa").write_text(f">one\n{letters}\n>other\n{other}\n")
    genome = differential._Genome(str(tmp_path / "strands.fa"))
    start, end = np.array([1_000, 3_000, 3_400, 6_500]), np.array([1_400, 3_400, 3_800, 9_000])
    copies = genome.copies("one", start, end)
    assert copies == pytest.approx([1.0, 10.0, 1.0, 1.0], rel=0.05)
    start, end = len(letters) - np.minimum(end, len(letters))[::-1], len(letters) - start[::-1]
    assert np.array_equal(genome.copies("other", start, end)[::-1], copies)


def test_sequence_is_read_right_whatever_the_lines_are(tmp_path):
    letters = "".join(np.random.default_rng(24).choice(list("ACGTacgtN"), 5_000))
    even = "\n".join(letters[i:i + 50] for i in range(0, 5_000, 50))

    def check(name, plain=True):
        genome = differential._Genome(str(tmp_path / f"{name}.fa"))
        genome.plain = plain                                         # if not, it is read as compressed files are
        for start, end in ((0, 5_000), (-3, 47), (49, 51), (4_960, 5_003), (120, 130)):
            expected = "".join(letters[i] if 0 <= i < 5_000 else "N" for i in range(start, end))
            assert genome.read("chrα", start, end).tobytes().decode().upper() == expected.upper()
        with ThreadPoolExecutor(4) as pool:
            pieces = pool.map(lambda start: genome.read("chrα", start, start + 100).tobytes().decode(), range(0, 5_000, 100))
            assert "".join(pieces).upper() == letters.upper()

    for name, text in (("even", even + "\n"), ("no_last_newline", even), ("windows", even.replace("\n", "\r\n") + "\r\n"), ("one_line", letters + "\n")):
        (tmp_path / f"{name}.fa").write_bytes(f">chrα\n{text}".encode("utf-8"))
        check(name)
        check(name, plain=False)
    # an index that no longer fits, since a letter was taken out
    path, index = tmp_path / "even.fa", tmp_path / "even.fa.fai"
    path.write_bytes(f">chrα\n{even[:60]}{even[61:]}\n".encode("utf-8"))
    os.utime(index, (path.stat().st_mtime + 10, path.stat().st_mtime + 10))
    genome = differential._Genome(str(path))
    for start, end in ((0, 40), (52, 60), (0, 4_000)):
        assert not np.isin(genome.read("chrα", start, end), np.frombuffer(b"\n\r\0", dtype=np.uint8)).any()


def test_a_genome_that_comes_back_is_used(tmp_path):
    """The table is kept for the footprints, but not beyond a change of what it was made from."""
    rng = np.random.default_rng(25)
    fragments, genome, elsewhere = np.concatenate([background(rng, 20_000), around(rng, POSITIONS, 30, 0.2)]), tmp_path / "g.fa", tmp_path / "elsewhere.fa"
    genome.write_text(">chr1\n" + "".join(rng.choice(list("ACGT"), 2_000_000)) + "\n")
    write(tmp_path / "g.tsv.gz", fragments)
    data = intaglio.ingest_fragments(tmp_path / "g.tsv.gz", ["BULK"], {"chr1": 2_000_000}, fasta_path=str(genome), shard_dir=tmp_path / "g")
    genome.rename(elsewhere)
    with pytest.warns(RuntimeWarning):
        without = intaglio.call_accessible_elements(data)
    elsewhere.rename(genome)
    assert not np.array_equal(without["expected"], intaglio.call_accessible_elements(data)["expected"])


def test_tandem_repeats_need_more_fragments(tmp_path):
    """200 bp that stand five times in a row in the reference hold four times as many fragments as elsewhere: that is no sign."""
    rng = np.random.default_rng(8)
    letters = rng.choice(list("ACGT"), 2_000_000)
    for x in POSITIONS[::2]:
        letters[x - 500:x + 500] = np.tile(letters[x - 500:x - 300], 5)
    (tmp_path / "g.fa").write_text(">chr1\n" + "".join(letters) + "\n")
    fragments = np.concatenate([background(rng, 60_000), around(rng, POSITIONS, 40, 0.55, spread=150)])
    p = elements(tmp_path, "repeats", fragments, fasta_path=tmp_path / "g.fa")
    p = p[p.significant]
    held = ((p.start.to_numpy() <= POSITIONS[:, None]) & (POSITIONS[:, None] < p.end.to_numpy())).any(axis=1)
    assert held[::2].mean() < 0.1 and held[1::2].mean() > 0.9


def test_no_factor_is_called_where_nothing_is_open(tmp_path):
    rng = np.random.default_rng(9)
    size, word = 600_000, "GACTAGCCATTGCATG"
    sequence = rng.choice(list("ACGT"), size)
    sites = np.arange(10_000, size - 10_000, 6_000)
    for x in sites:
        sequence[x - 8:x + 8] = list(word)
    (tmp_path / "g.fa").write_text(">chr1\n" + "".join(sequence) + "\n")
    prob = np.full((16, 4), 0.01)
    prob[np.arange(16), ["ACGT".index(b) for b in word]] = 0.97
    log_odds = np.log2(prob / 0.25)
    motif = intaglio.MotifPWM("M", "M", prob, log_odds, (prob * log_odds).sum(axis=1), float(log_odds.max(axis=1).sum()), 20.0)

    def bound(name, fragments):
        """What is said about the sites if no fragment is cut within 14 bp of one."""
        near = np.searchsorted(sites, fragments[:, :2]).clip(1, sites.size - 1)
        distance = np.minimum(abs(fragments[:, :2] - sites[near - 1]), abs(fragments[:, :2] - sites[near])).min(axis=1)
        data = intaglio.ingest_fragments(
            write(tmp_path / f"{name}.tsv.gz", fragments[distance >= 14]), ["BULK"], {"chr1": size}, fasta_path=tmp_path / "g.fa", shard_dir=tmp_path / name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            calls, _ = intaglio.footprint_tfs(data, intaglio.fit_tn5_bias_model(data), [motif])
        return calls[np.isin(calls["center"], np.concatenate([sites - 1, sites, sites + 1]))]

    opened = bound("open", np.concatenate([background(rng, 60_000, size), around(rng, sites, 1200, 0.2)]))
    # Carve steric holes at only 2 of ~97 closed-DNA sites (leaving ~95 sites undisturbed so rho_m stays closed-normal;
    # ablating footprinting.py's open-place gate would falsely call these 2 deep steric holes!)
    bg_closed = background(rng, 1_200_000, size)
    hole_sites = sites[:2]
    d_hole = np.minimum(abs(bg_closed[:, :2] - hole_sites[0]), abs(bg_closed[:, :2] - hole_sites[1])).min(axis=1)
    data_closed = intaglio.ingest_fragments(
        write(tmp_path / "closed2.tsv.gz", bg_closed[d_hole >= 14]),
        ["BULK"], {"chr1": size}, fasta_path=tmp_path / "g.fa", shard_dir=tmp_path / "closed2",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        calls_closed, _ = intaglio.footprint_tfs(data_closed, intaglio.fit_tn5_bias_model(data_closed), [motif])
    closed = calls_closed[np.isin(calls_closed["center"], np.concatenate([sites - 1, sites, sites + 1]))]
    assert (opened["p_bind"] >= 0.5).mean() > 0.8
    hole_rows = closed[np.isin(closed["center"], np.concatenate([hole_sites - 1, hole_sites, hole_sites + 1]))]
    assert len(hole_rows) == 2 and len(closed) >= len(opened) - 2
    assert (closed["p_bind"] <= 0.05).all() and (closed["fp_qvalue"] == 1).all()


def test_genome_reader_crlf_irregular_wrap_and_malformed_fai(tmp_path):
    """_Genome.read matches pyfaidx on CRLF, irregular interior wrap, and malformed .fai fallback."""
    from intaglio.differential import _Genome

    seq = "ACGTNacgtn" * 17 + "GATTACA"
    for name, body in [
        ("crlf.fa", ">chr1\r\n" + "\r\n".join(seq[i : i + 20] for i in range(0, len(seq), 20)) + "\r\n"),
        ("short_last.fa", ">chr1\n" + "\n".join(seq[i : i + 30] for i in range(0, len(seq), 30)) + "\n"),
    ]:
        fp = tmp_path / name
        fp.write_bytes(body.encode("ascii"))
        g = _Genome(str(fp))
        try:
            got = bytes(g.read("chr1", -5, len(seq) + 4)).decode("ascii")
            assert got.upper() == "NNNNN" + seq.upper() + "NNNN"
        finally:
            g.fasta.close()

    # Malformed .fai (lenc=0) must bypass fast path and fall back cleanly to pyfaidx without ZeroDivisionError
    from types import SimpleNamespace
    import threading
    g_stub = object.__new__(_Genome)
    g_stub.path, g_stub.plain, g_stub.lock = str(tmp_path / "mal.fa"), True, threading.Lock()
    g_stub.fasta = SimpleNamespace(
        faidx=SimpleNamespace(index={"chr1": SimpleNamespace(lenc=0, lenb=0, offset=0)}),
        __getitem__=lambda self, k: seq.upper(),
    )
    # Use a real callable class for subscripting
    class _FakeFasta:
        faidx = SimpleNamespace(index={"chr1": SimpleNamespace(lenc=0, lenb=0, offset=0)})
        def __getitem__(self, k): return seq.upper()
        def __contains__(self, k): return k == "chr1"
    g_stub.fasta = _FakeFasta()
    got = bytes(g_stub.read("chr1", 0, len(seq))).decode("ascii")
    assert got == seq.upper()


def test_openness_native_abi_edge_guards():
    """New C++20 openness kernels must safely no-op on zero sizes, invalid k, or out-of-bounds cuts."""
    from intaglio._native import get_native_lib
    from intaglio.openness import pointers

    lib = get_native_lib()
    assert lib is not None
    seq = np.frombuffer(b"ACGTACGTACGTACGT", dtype=np.uint8)
    w = np.ones(1, dtype=np.int64)
    cuts = np.array([-5, 1000], dtype=np.int32)
    got = np.zeros(16, dtype=np.int64)
    due = np.zeros(16, dtype=np.int64)
    lib.intaglio_count_kmers(*pointers(seq, w, cuts, got, due), 2, 10, 2, 64)
    assert got.sum() == 0 and due.sum() > 0
    # Invalid k=0 / k=32 must safely no-op without UB
    copies = np.full(2, -1.0, dtype=np.float64)
    beg = np.array([0, 5], dtype=np.int64)
    end = np.array([10, 5], dtype=np.int64)
    lib.intaglio_copies_within(*pointers(seq, beg, end, copies), 2, 0)
    assert np.all(copies == -1.0)
    lib.intaglio_copies_within(*pointers(seq, beg, end, copies), 2, 32)
    assert np.all(copies == -1.0)
    lib.intaglio_copies_within(*pointers(seq, beg, end, copies), 2, 8)
    assert copies[0] >= 1.0 and copies[1] == 1.0
