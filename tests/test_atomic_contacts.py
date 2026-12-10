"""Contact topology, edge-frame relabelling and hysteresis timing."""

import itertools

import numpy as np
import pytest

from src.ChangepointAnalysis import atomic_contacts as ac


def _code(d1=(), pole=(), eq=()):
    bits = lambda idx, off: sum(1 << (off + k) for k in idx)  # noqa: E731
    return bits(d1, 0) | bits(pole, 6) | bits(eq, 12)


def test_each_sandwich_spans_one_belt_edge():
    for (a, b), (c, b_eq) in zip(ac.POLE_PAIRS, ac.EQ_PAIRS):
        assert b == b_eq
        assert (b, c) in ac.D1_PAIRS
        assert a != c
    assert sorted(ac.EQ_EDGE) == list(range(6))


def test_automorphisms_act_freely_on_contacts():
    perms = ac.automorphisms()
    assert len(perms) == 6
    for kind in ("pole", "eq", "d1"):
        images = {tuple(ac.pair_image(g, kind)) for g in perms}
        assert len(images) == 6
        for k in range(6):
            assert sorted(ac.pair_image(g, kind)[k] for g in perms) == list(range(6))


def test_edge_frame_roles_of_edge_m5_m0():
    g = ac.perm_to_edge0(5)
    assert ac.pair_image(g, "d1")[5] == 0
    where = {int(ac.pair_image(g, "pole")[k]): ac.contact_label("pole", k) for k in range(6)}
    assert where[0] == "π M5>M3"  # R2-end donor
    assert where[4] == "π M0>M1"  # R3-end donor
    assert where[2] == "π M4>M5"  # R2-end acceptor
    assert where[3] == "π M2>M0"  # R3-end acceptor
    assert ac.POLE_ROLES[0] == "R2-end donor" and ac.POLE_ROLES[4] == "R3-end donor"


def test_relabel_moves_value_to_image():
    values = np.arange(6.0)
    for g in ac.automorphisms():
        moved = ac.relabel(values, g, "pole")
        image = ac.pair_image(g, "pole")
        for k in range(6):
            assert moved[image[k]] == values[k]


def test_canonical_orientation_of_murata_motifs():
    for edge in range(6):
        code, _ = ac.canonical_pattern(_code(d1=(edge,)))
        assert ac.pattern_tag(code) == "E0 / - / -"
    for k in range(6):
        code, _ = ac.canonical_pattern(_code(pole=(k,)))
        assert ac.pattern_tag(code) == "- / P4 / -"
    for edge in range(6):
        g = ac.perm_to_edge0(edge)
        inverse = {int(ac.pair_image(g, "pole")[k]): k for k in range(6)}
        donors = (inverse[0], inverse[4])
        code, _ = ac.canonical_pattern(_code(d1=(edge,), pole=donors))
        assert ac.pattern_tag(code) == "E0 / P0 P4 / -"
        assert ac.describe_pattern(code) == "d1 long: edge | π open: R3-end donor, R2-end donor"


def test_canonical_code_is_invariant_under_relabelling():
    rng = np.random.default_rng(3)
    for _ in range(40):
        d1, pole, eq = (tuple(np.flatnonzero(rng.random(6) < 0.3)) for _ in range(3))
        base, _ = ac.canonical_pattern(_code(d1, pole, eq))
        for g in ac.automorphisms():
            moved = [tuple(sorted(int(ac.pair_image(g, kind)[k]) for k in idx)) for kind, idx in zip(("d1", "pole", "eq"), (d1, pole, eq))]
            assert ac.canonical_pattern(_code(*moved))[0] == base


def test_canonicalize_frames_puts_long_edge_first():
    pole = np.full((2, 6), 4.0)
    eq = np.full((2, 6), 4.0)
    d1 = np.full((2, 6), 4.5)
    d1[0, 3] = 8.0
    d1[1, 5] = 8.0
    canon, _, moved = ac.canonicalize_frames({"pole": pole, "eq": eq, "d1": d1})
    assert all(ac.pattern_tag(int(c)) == "E0 / - / -" for c in canon)
    assert np.allclose(moved["d1"][:, 0], 8.0)


def test_motif_columns_matched_by_pair_not_edge_index():
    names = []
    for k, (a, b) in zip(itertools.count(5, -1), ac.POLE_PAIRS):
        names.append(f"cation_pi_pole_e{k}_m{a}pole_m{b}ph")
    for k, (c, b) in enumerate(ac.EQ_PAIRS):
        names.append(f"cation_pi_eq_e{k}_m{c}eq_m{b}ph")
    for k, (i, j) in enumerate(ac.D1_PAIRS):
        names.append(f"equator_d1_e{k}_m{i}r2_m{j}r3")
        names.append(f"equator_d2_e{k}_m{i}cpy_m{j}r3")
    cols = ac.motif_contact_columns(reversed(names))
    assert cols["pole"][0] == "cation_pi_pole_e5_m0pole_m1ph"
    assert cols["eq"][2] == "cation_pi_eq_e2_m4eq_m0ph"
    with pytest.raises(KeyError):
        ac.motif_contact_columns(names[1:])


def test_core_states_hysteresis():
    x = np.array([6.0, 3.0, 6.0, 7.0, 6.0, 4.9, 6.0, 6.6])
    assert ac.core_states(x, 5.0, 6.5).tolist() == [0, 0, 0, 1, 1, 0, 0, 1]
    assert ac.core_states(np.array([6.0, 6.0, 7.0]), 5.0, 6.5).tolist() == [1, 1, 1]
    two = ac.core_states(np.column_stack([x, np.full(8, 6.0)]), 5.0, 6.5)
    assert two[:, 1].tolist() == [0] * 8


def test_switch_lag_last_and_next_switch():
    states = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    opens, closes = ac.switches(states)
    assert opens.tolist() == [2, 6] and closes.tolist() == [4]
    assert ac.switch_lag(opens, closes, states, 3, to_open=True) == -1.0
    assert ac.switch_lag(opens, closes, states, 5, to_open=True) == 1.0
    assert ac.switch_lag(opens, closes, states, 5, to_open=False) == -1.0
    assert np.isnan(ac.switch_lag(opens, closes, states, 1, to_open=False))


def test_open_in_episode_counts_only_the_long_d1_stretch():
    # d1 long over frames 10..19: opened at 10, closed at 20
    lag = np.array([-30.0, 4.0, 12.0, np.nan])
    state = np.array([1, 0, 0, 0])
    assert ac.open_in_episode(lag, state, 10, 10, to_open=True).tolist() == [True, True, False, False]
    # at the closing switch (frame 20): still open, closed at 15, closed at 10 (as the stretch began), never open
    lag = np.array([30.0, -5.0, -10.0, np.nan])
    assert ac.open_in_episode(lag, np.array([1, 0, 0, 0]), 10, 10, to_open=False).tolist() == [
        True,
        True,
        False,
        False,
    ]


def test_pole_contact_states_split_murata_classes_by_pole():
    pole = np.full((10, 6), 4.0)
    d1 = np.full((10, 6), 4.5)
    pole[1, 4] = 7.0
    pole[2, 4], d1[2, 0] = 7.0, 8.0
    pole[3, [0, 4]] = 7.0
    pole[4, [0, 4]], d1[4, 0] = 7.0, 8.0
    pole[5, [3, 4]] = 7.0  # both contacts of M4: off its pole
    pole[6, [3, 4]], d1[6, 0] = 7.0, 8.0
    pole[7, [0, 3, 4]], d1[7, 0] = 7.0, 8.0
    pole[8, [0, 1, 3, 4]], d1[8, 0] = 7.0, 8.0
    d1[9, [0, 4]] = 8.0
    assert ac.pole_contact_states(pole, d1).tolist() == list(ac.CONTACT_STATES[:10])


def test_first_donor_fates_name_the_next_contact_from_the_first():
    ps = np.zeros((20, 6), dtype=np.int8)
    ds = np.zeros((20, 6), dtype=np.int8)
    ps[2:8, 1] = 1  # π M1>M2, the R3-end donor of M3–M1
    ps[5:8, 3] = 1  # π M3>M4, the R2-end donor of M3–M1
    ds[4, 3] = 1
    ps[12:14, 4] = 1
    ps[18:20, 2] = 1
    fates = ac.first_donor_fates(ps, ds)
    assert [(f["frame"], f["contact"], f["fate"], f["dwell"], f["half_hinge"]) for f in fates] == [
        (2, 1, "P0", 3, True),
        (12, 4, "closes", 2, False),
        (18, 2, "censored", 2, False),
    ]


def test_single_edge_stretches_split_at_a_second_long_edge():
    ds = np.zeros((17, 6), dtype=np.int8)
    ds[3:10, 2] = 1
    ds[8:15, 4] = 1
    assert ac.single_edge_stretches(ds, 3) == [(2, 3, 8), (4, 10, 15)]
    assert ac.single_edge_stretches(ds, 6) == []
    assert ac.single_edge_stretches(np.zeros((0, 6)), 1) == []
