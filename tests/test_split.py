from collections import Counter

from src.data.make_pilot import make_pilot
from src.data.split import (drop_leaking, jaccard, sample_spotcheck, stratified_split, stratified_take,
                            word_set)


def _records(n_idiom=700, n_proverb=300):
    recs = []
    for i in range(n_idiom):
        recs.append({"id": f"tr-{i:05d}", "type": "idiom", "turkish": f"deyim kelime{i} ortak{i % 7}"})
    for i in range(n_proverb):
        recs.append({"id": f"tr-{n_idiom + i:05d}", "type": "proverb", "turkish": f"atasözü sözcük{i} bir{i % 5}"})
    return recs


def test_sizes_stratification_and_disjointness():
    train, val, test = stratified_split(_records(), 200, 200, seed=42)
    assert (len(test), len(val), len(train)) == (200, 200, 600)
    assert Counter(r["type"] for r in test) == {"idiom": 140, "proverb": 60}
    assert Counter(r["type"] for r in val) == {"idiom": 140, "proverb": 60}
    ids = [r["id"] for r in train + val + test]
    assert len(ids) == len(set(ids)) == 1000


def test_deterministic_and_seed_sensitive():
    a = stratified_split(_records(), 200, 200, seed=42)
    b = stratified_split(_records(), 200, 200, seed=42)
    c = stratified_split(_records(), 200, 200, seed=7)
    assert a == b
    assert a[2] != c[2]


def test_take_quota_remainders():
    recs = _records(3, 3)
    taken, rest = stratified_take(recs, 3)
    assert len(taken) == 3 and len(rest) == 3
    assert Counter(r["type"] for r in taken) == {"idiom": 2, "proverb": 1} or \
        Counter(r["type"] for r in taken) == {"idiom": 1, "proverb": 2}


def test_jaccard_and_leakage():
    assert jaccard(word_set("a b c d e"), word_set("a b c d e f")) > 0.8 - 1e-9
    assert jaccard(frozenset(), frozenset()) == 0.0
    held = [{"id": "h", "type": "idiom", "turkish": "Ağzı kulaklarında, çok sevinçli"}]
    train = [
        {"id": "t1", "type": "idiom", "turkish": "ağzı kulaklarında çok sevinçli"},   # identical words
        {"id": "t2", "type": "idiom", "turkish": "ağzı kulaklarında çok"},           # 3/4 = 0.75 -> kept
        {"id": "t3", "type": "idiom", "turkish": "tamamen farklı söz"},
    ]
    kept, dropped = drop_leaking(train, held, 0.8)
    assert [r["id"] for r in dropped] == ["t1"]
    assert [r["id"] for r in kept] == ["t2", "t3"]


def test_spotcheck():
    train = _records()
    ids = sample_spotcheck(train, 100)
    assert len(ids) == len(set(ids)) == 100 and ids == sorted(ids)
    assert len(sample_spotcheck(train[:10], 100)) == 10


def test_pilot_sizes():
    train, test = make_pilot(_records(), 200, 50)
    assert (len(train), len(test)) == (150, 50)
    assert not {r["id"] for r in train} & {r["id"] for r in test}
    assert Counter(r["type"] for r in test) == {"idiom": 35, "proverb": 15}
