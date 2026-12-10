"""Atom-level contacts of the GSA cage, read in the orientation of one belt edge.

The motif pass (``*_motif_rmsd.csv``) stores three kinds of contact every 1 ps:

- pole cation–π: the pole Py⁺ of monomer a over the Ph of its pole neighbour b,
  one per directed pair in ``POLE_PAIRS``;
- equatorial cation–π: the equatorial Py⁺ of monomer c over that same Ph, where
  c is the R3 partner of b, so each sandwich also spans one belt edge
  (``EQ_PAIRS``);
- d1 and d2: R2 ipso carbon (d1) or C_Py (d2) of monomer i to the R3 ipso carbon
  of monomer j, one per directed equatorial edge in ``D1_PAIRS``.

Columns are matched by monomer pair, not by the motif edge index. The six
automorphisms of the directed contact graph act on each contact set without a
fixed point, so a frame with one long d1 has exactly one relabelling that puts
that edge at ``E0 = (M0 R2, M4 R3)``. In that orientation the contacts are named
from the edge: the pole contact each end donates and accepts, the far contact of
each pole, and the equatorial π that spans each belt edge.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .metastable_catalog import DEFAULT_D1_EDGES, DEFAULT_POLE_EDGES, contact_automorphisms

POLE_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3))
D1_PAIRS: tuple[tuple[int, int], ...] = ((0, 4), (1, 5), (2, 3), (3, 1), (4, 2), (5, 0))
_R3_PARTNER = dict(D1_PAIRS)
EQ_PAIRS: tuple[tuple[int, int], ...] = tuple((_R3_PARTNER[b], b) for _, b in POLE_PAIRS)
if set(POLE_PAIRS) != set(DEFAULT_POLE_EDGES) or set(D1_PAIRS) != set(DEFAULT_D1_EDGES):
    raise RuntimeError("contact pairs disagree with metastable_catalog")

KINDS: tuple[str, ...] = ("pole", "eq", "d1", "d2")
PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "pole": POLE_PAIRS,
    "eq": EQ_PAIRS,
    "d1": D1_PAIRS,
    "d2": D1_PAIRS,
}

# Murata's open/elongated lines; the equatorial π uses the pole line.
POLE_OPEN_A = 6.5
EQ_OPEN_A = 6.5
D1_LONG_A = 7.0
D1_CLOSED_A = 5.5

# Order of the belt around the equator; consecutive monomers share a d1 edge.
BELT_ORDER: tuple[int, ...] = (0, 4, 2, 3, 1, 5)

# Names of the contacts once a broken edge sits at E0 = (M0 R2, M4 R3).
POLE_ROLES: tuple[str, ...] = (
    "R2-end donor",
    "R2-pole far",
    "R2-end acceptor",
    "R3-end acceptor",
    "R3-end donor",
    "R3-pole far",
)
D1_ROLES: tuple[str, ...] = (
    "edge",
    "R2-side 2nd edge",
    "R3-side 2nd edge",
    "opposite edge",
    "R3-side edge",
    "R2-side edge",
)
EQ_EDGE: tuple[int, ...] = tuple(D1_PAIRS.index((b, c)) for c, b in EQ_PAIRS)
EQ_ROLES: tuple[str, ...] = tuple(D1_ROLES[e] for e in EQ_EDGE)

# Tie-break among relabellings: the R3-end donor first, then the R2-end donor.
POLE_RANK: tuple[int, ...] = (1, 5, 3, 2, 0, 4)
D1_RANK: tuple[int, ...] = (0, 4, 3, 5, 1, 2)
EQ_RANK: tuple[int, ...] = tuple(D1_RANK[e] for e in EQ_EDGE)
_RANK = {"pole": POLE_RANK, "eq": EQ_RANK, "d1": D1_RANK}
ROLES = {"pole": POLE_ROLES, "eq": EQ_ROLES, "d1": D1_ROLES, "d2": D1_ROLES}

_COLUMN_RE = {
    "pole": re.compile(r"^cation_pi_pole_e\d+_m(\d+)pole_m(\d+)ph$"),
    "eq": re.compile(r"^cation_pi_eq_e\d+_m(\d+)eq_m(\d+)ph$"),
    "d1": re.compile(r"^equator_d1_e\d+_m(\d+)r2_m(\d+)r3$"),
    "d2": re.compile(r"^equator_d2_e\d+_m(\d+)cpy_m(\d+)r3$"),
}


def motif_contact_columns(columns: Iterable[str]) -> dict[str, list[str]]:
    """Motif column of every contact, in ``PAIRS[kind]`` order."""
    found: dict[str, dict[tuple[int, int], str]] = {kind: {} for kind in KINDS}
    for col in columns:
        for kind, pattern in _COLUMN_RE.items():
            match = pattern.match(str(col))
            if match:
                found[kind][(int(match.group(1)), int(match.group(2)))] = str(col)
    out: dict[str, list[str]] = {}
    for kind in KINDS:
        missing = [pair for pair in PAIRS[kind] if pair not in found[kind]]
        if missing:
            raise KeyError(f"motif columns lack {kind} contacts {missing}")
        out[kind] = [found[kind][pair] for pair in PAIRS[kind]]
    return out


def contact_label(kind: str, k: int) -> str:
    """``π M0>M1`` (pole Py⁺ of M0 over Ph of M1), ``πeq M5>M1``, ``d1 M0–M4``."""
    a, b = PAIRS[kind][int(k)]
    if kind == "pole":
        return f"π M{a}>M{b}"
    if kind == "eq":
        return f"πeq M{a}>M{b}"
    return f"{kind} M{a}–M{b}"


@lru_cache(maxsize=1)
def automorphisms() -> tuple[tuple[int, ...], ...]:
    """The six monomer relabellings that keep pole and belt contacts directed."""
    perms = tuple(tuple(int(x) for x in p) for p in contact_automorphisms())
    if len(perms) != 6:
        raise RuntimeError(f"expected 6 contact automorphisms, found {len(perms)}")
    return perms


@lru_cache(maxsize=None)
def _image(perm: tuple[int, ...], kind: str) -> tuple[int, ...]:
    pairs = PAIRS[kind]
    index = {pair: k for k, pair in enumerate(pairs)}
    return tuple(index[(perm[a], perm[b])] for a, b in pairs)


def pair_image(perm: Sequence[int], kind: str) -> np.ndarray:
    """Position, in ``PAIRS[kind]``, of the image of each contact under *perm*."""
    return np.asarray(_image(tuple(int(x) for x in perm), kind), dtype=int)


def relabel(values: np.ndarray, perm: Sequence[int], kind: str) -> np.ndarray:
    """Move each contact's value (last axis) to the position of its image."""
    values = np.asarray(values)
    out = np.empty_like(values)
    out[..., pair_image(perm, kind)] = values
    return out


@lru_cache(maxsize=None)
def perm_to_edge0(edge: int) -> tuple[int, ...]:
    """The relabelling that carries ``D1_PAIRS[edge]`` onto E0."""
    hits = [g for g in automorphisms() if _image(g, "d1")[int(edge)] == 0]
    if len(hits) != 1:
        raise RuntimeError(f"edge {edge} has {len(hits)} relabellings onto E0")
    return hits[0]


def _bits(code: int, offset: int) -> tuple[int, ...]:
    return tuple(k for k in range(6) if (int(code) >> (offset + k)) & 1)


def pattern_codes(long_d1: np.ndarray, open_pole: np.ndarray, open_eq: np.ndarray) -> np.ndarray:
    """One integer per frame: bits 0–5 long d1, 6–11 open pole π, 12–17 open eq π."""
    weights = 1 << np.arange(6, dtype=np.int64)
    return (
        np.asarray(long_d1, dtype=np.int64) @ weights
        | (np.asarray(open_pole, dtype=np.int64) @ weights) << 6
        | (np.asarray(open_eq, dtype=np.int64) @ weights) << 12
    )


def decode_pattern(code: int) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """``(long d1, open pole π, open eq π)`` index sets of a pattern code."""
    return _bits(code, 0), _bits(code, 6), _bits(code, 12)


@lru_cache(maxsize=None)
def canonical_pattern(code: int) -> tuple[int, tuple[int, ...]]:
    """Canonical code of a pattern and the relabelling that reaches it.

    The canonical orientation is the smallest ``(long d1, open pole, open eq)``
    ranks over the six relabellings, with ranks that put one long edge at E0,
    then prefer the R3-end donor and then the R2-end donor of that edge. A
    single long edge therefore always lands on E0, and a single open pole
    contact on the R3-end donor of E0.
    """
    sets = decode_pattern(code)
    best_key = None
    best = (int(code), automorphisms()[0])
    for g in automorphisms():
        images = [tuple(_image(g, kind)[k] for k in idx) for kind, idx in zip(("d1", "pole", "eq"), sets)]
        key = tuple(
            tuple(sorted(_RANK[kind][k] for k in image))
            for kind, image in zip(("d1", "pole", "eq"), images)
        )
        if best_key is None or key < best_key:
            best_key = key
            masks = [sum(1 << k for k in image) for image in images]
            best = (masks[0] | masks[1] << 6 | masks[2] << 12, g)
    return best


def describe_pattern(code: int) -> str:
    """Role names of a canonical pattern, e.g. ``d1 long: edge | π open: R2-end donor, R3-end donor``."""
    d1, pole, eq = decode_pattern(code)
    parts = []
    if d1:
        parts.append("d1 long: " + ", ".join(D1_ROLES[k] for k in sorted(d1, key=lambda k: D1_RANK[k])))
    if pole:
        parts.append("π open: " + ", ".join(POLE_ROLES[k] for k in sorted(pole, key=lambda k: POLE_RANK[k])))
    if eq:
        parts.append("πeq open: " + ", ".join(EQ_ROLES[k] for k in sorted(eq, key=lambda k: EQ_RANK[k])))
    return " | ".join(parts) if parts else "all closed"


def pattern_tag(code: int) -> str:
    """Compact canonical label, e.g. ``E0 / P0 P4 / -``."""
    d1, pole, eq = decode_pattern(code)

    def fmt(prefix: str, idx: tuple[int, ...]) -> str:
        return " ".join(f"{prefix}{k}" for k in idx) if idx else "-"

    return f"{fmt('E', d1)} / {fmt('P', pole)} / {fmt('Q', eq)}"


def contact_states(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Boolean open/long flags from distance arrays keyed by contact kind."""
    return {
        "pole": np.asarray(arrays["pole"]) >= POLE_OPEN_A,
        "eq": np.asarray(arrays["eq"]) >= EQ_OPEN_A,
        "d1": np.asarray(arrays["d1"]) >= D1_LONG_A,
    }


def canonicalize_frames(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Canonical pattern code per frame, the relabelling index used, and relabelled distances."""
    states = contact_states(arrays)
    codes = pattern_codes(states["d1"], states["pole"], states["eq"])
    perms = automorphisms()
    perm_index = {g: i for i, g in enumerate(perms)}
    unique, inverse = np.unique(codes, return_inverse=True)
    unique_canon = np.empty_like(unique)
    unique_which = np.empty(unique.shape, dtype=int)
    for i, code in enumerate(unique):
        c_code, g = canonical_pattern(int(code))
        unique_canon[i] = c_code
        unique_which[i] = perm_index[g]
    canon = unique_canon[inverse.reshape(codes.shape)]
    which = unique_which[inverse.reshape(codes.shape)]
    out: dict[str, np.ndarray] = {}
    for kind, values in arrays.items():
        values = np.asarray(values, dtype=float)
        moved = np.empty_like(values)
        for i, g in enumerate(perms):
            rows = which == i
            if rows.any():
                moved[rows] = relabel(values[rows], g, kind)
        out[kind] = moved
    return canon, which, out


def core_states(values: np.ndarray, closed_below: float, open_at: float) -> np.ndarray:
    """Two-state path with hysteresis, per column of *values* (frames first).

    A frame is 1 once the distance reaches ``open_at`` and 0 once it drops
    below ``closed_below``; frames in between keep the last core visited, and
    frames before the first core visit take that first core. A column that
    never enters a core is 0.
    """
    x = np.asarray(values, dtype=float)
    flat = x.ndim == 1
    if flat:
        x = x[:, None]
    raw = np.full(x.shape, -1, dtype=np.int8)
    raw[x >= open_at] = 1
    raw[x < closed_below] = 0
    seen = raw >= 0
    rows = np.where(seen, np.arange(x.shape[0])[:, None], -1)
    rows = np.maximum.accumulate(rows, axis=0)
    first = np.where(seen.any(axis=0), seen.argmax(axis=0), 0)
    rows = np.where(rows < 0, first[None, :], rows)
    out = np.take_along_axis(raw, rows, axis=0)
    out[:, ~seen.any(axis=0)] = 0
    return out[:, 0] if flat else out


def switches(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame indices where a 0/1 path turns 1 (opens) and turns 0 (closes)."""
    s = np.asarray(states, dtype=np.int8)
    step = np.diff(s)
    return np.flatnonzero(step > 0) + 1, np.flatnonzero(step < 0) + 1


def switch_lag(opens: np.ndarray, closes: np.ndarray, states: np.ndarray, t: int, *, to_open: bool) -> float:
    """Frames from *t* to the switch that put a contact in its state at *t* (≤ 0), or to the next one (> 0).

    With ``to_open`` the switch is a closed→open step: a contact already open
    at *t* gives the (non-positive) lag of its last opening, a closed one the
    lag of its next opening. NaN when that switch is outside the path.
    """
    target = 1 if to_open else 0
    events = opens if to_open else closes
    if int(states[t]) == target:
        k = np.searchsorted(events, t, side="right") - 1
        return float(events[k] - t) if k >= 0 else float("nan")
    k = np.searchsorted(events, t, side="right")
    return float(events[k] - t) if k < len(events) else float("nan")


def open_in_episode(lag, state, dwell_before, dwell_after, *, to_open: bool):
    """Whether a contact is open at some frame of the long-d1 stretch next to a d1 switch.

    *lag* and *state* are what :func:`switch_lag` and the core path give at the
    switch. At a d1 opening the stretch is the *dwell_after* frames that
    follow: the contact counts if it is open at the switch or opens inside
    them. At a closing the stretch is the *dwell_before* frames that precede
    it: the contact counts if it is still open at the switch or closed inside
    them. Scalars and arrays both work.
    """
    lag = np.asarray(lag, dtype=float)
    state = np.asarray(state)
    finite = np.isfinite(lag)
    if to_open:
        return (state == 1) | (finite & (lag < np.asarray(dwell_after, dtype=float)))
    return (state == 1) | (finite & (lag > -np.asarray(dwell_before, dtype=float)))


# Murata's classes split by where the open pole contacts sit. Any two contacts of
# one pole share a monomer, so two open on one pole is a monomer off its pole.
CONTACT_STATES: tuple[str, ...] = (
    "closed",  # A
    "one open",  # B
    "half hinge",  # B with one long d1
    "one per pole",  # C1: one open contact on each pole
    "hinge",  # C2: one on each pole, one long d1
    "lifted",  # two or more on one pole, no long d1 (C1 or other)
    "peel",  # two or more on one pole, none on the other, one long d1 (C2 or other)
    "hinge + peel",  # two or more on one pole, one on the other, one long d1
    "both poles lifted",  # two or more on each pole, one long d1
    "two long",  # two or more long d1
    "other",
)


def pole_open_counts(pole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Open pole contacts per frame on the busier and on the quieter pole (``POLE_PAIRS`` columns)."""
    op = np.asarray(pole, dtype=float) >= POLE_OPEN_A
    first, second = op[:, :3].sum(axis=1), op[:, 3:].sum(axis=1)
    return np.maximum(first, second), np.minimum(first, second)


def pole_contact_states(pole: np.ndarray, d1: np.ndarray) -> np.ndarray:
    """``CONTACT_STATES`` name of every frame, from open pole contacts per pole and long d1."""
    hi, lo = pole_open_counts(pole)
    nlong = (np.asarray(d1, dtype=float) >= D1_LONG_A).sum(axis=1)
    out = np.full(hi.shape, "other", dtype=object)
    rules = (
        ("closed", (hi == 0) & (nlong == 0)),
        ("one open", (hi == 1) & (lo == 0) & (nlong == 0)),
        ("half hinge", (hi == 1) & (lo == 0) & (nlong == 1)),
        ("one per pole", (hi == 1) & (lo == 1) & (nlong == 0)),
        ("hinge", (hi == 1) & (lo == 1) & (nlong == 1)),
        ("lifted", (hi >= 2) & (nlong == 0)),
        ("peel", (hi >= 2) & (lo == 0) & (nlong == 1)),
        ("hinge + peel", (hi >= 2) & (lo == 1) & (nlong == 1)),
        ("both poles lifted", (hi >= 2) & (lo >= 2) & (nlong == 1)),
        ("two long", nlong >= 2),
    )
    for name, mask in rules:
        out[mask] = name
    return out


@lru_cache(maxsize=1)
def _relabel_to_p4() -> dict[int, tuple[int, ...]]:
    return {int(np.flatnonzero(pair_image(g, "pole") == 4)[0]): g for g in automorphisms()}


def first_donor_fates(pole_state: np.ndarray, d1_state: np.ndarray) -> list[dict[str, Any]]:
    """What follows each first pole contact to open from a closed cage.

    *pole_state* and *d1_state* are core paths (frames × 6, :func:`core_states`).
    An opening is a frame where one pole contact turns open after a frame with
    every pole contact closed and no d1 long. It lasts while that contact is
    the only open one. With the contact relabelled to P4, the fate is the role
    of the next contact to open (``"P0"``: the partner donor of the edge it
    gates, ``"P2"``: the partner on the edge where it is the R2-end donor,
    ``"P3"``/``"P5"``: a second contact on its pole, ``"P1"``: the far contact
    of the other pole), or ``"closes"``, ``"swap"`` (closes as another opens)
    or ``"censored"`` (still open at the end). ``half_hinge`` is whether the
    edge it gates went long during the dwell.
    """
    ps = np.asarray(pole_state, dtype=np.int8)
    ds = np.asarray(d1_state, dtype=np.int8)
    total, nlong = ps.sum(axis=1), ds.sum(axis=1)
    n = len(total)
    out: list[dict[str, Any]] = []
    for t in np.flatnonzero((total[1:] == 1) & (total[:-1] == 0) & (nlong[:-1] == 0)) + 1:
        first = int(np.flatnonzero(ps[t])[0])
        g = _relabel_to_p4()[first]
        gated = int(np.flatnonzero(pair_image(g, "d1") == 0)[0])
        u = t + 1
        while u < n and ps[u, first] == 1 and total[u] == 1:
            u += 1
        if u >= n:
            fate = "censored"
        elif ps[u, first] == 0:
            fate = "closes" if total[u] == 0 else "swap"
        else:
            second = next(int(c) for c in np.flatnonzero(ps[u]) if c != first)
            fate = f"P{int(pair_image(g, 'pole')[second])}"
        out.append(
            {
                "frame": int(t),
                "contact": first,
                "fate": fate,
                "dwell": int(u - t),
                "half_hinge": bool(ds[t:u, gated].any()),
            }
        )
    return out


def single_edge_stretches(d1_state: np.ndarray, min_frames: int = 1) -> list[tuple[int, int, int]]:
    """``(edge, start, end)`` of every run of frames with exactly one long d1, ``end`` exclusive."""
    ds = np.asarray(d1_state, dtype=np.int8)
    if ds.shape[0] == 0:
        return []
    single = np.where(ds.sum(axis=1) == 1, ds.argmax(axis=1), -1)
    cuts = np.flatnonzero(np.diff(single)) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts, len(single)]
    return [
        (int(single[s]), int(s), int(e)) for s, e in zip(starts, ends) if single[s] >= 0 and e - s >= min_frames
    ]


def _bonded_carbons(universe: Any, atom_ids: Iterable[int]) -> set[int]:
    ids = {int(a) for a in atom_ids}
    if not ids:
        return set()
    group = universe.select_atoms("id " + " ".join(str(a) for a in sorted(ids)))
    out: set[int] = set()
    for atom in group:
        if str(atom.name).upper().startswith("N") or str(getattr(atom, "element", "")).upper() == "N":
            for nb in atom.bonded_atoms:
                if int(nb.id) not in ids and str(nb.name).upper().startswith("C"):
                    out.add(int(nb.id))
    return out


def _ids(text: Any) -> set[int]:
    if text is None or (isinstance(text, float) and not np.isfinite(text)):
        return set()
    return {int(float(tok)) for tok in str(text).replace("|", " ").replace(",", " ").split()}


def hull_site_roles(
    universe: Any,
    monomer_selections: Sequence[str],
    sites: pd.DataFrame,
) -> pd.DataFrame:
    """Chemical name of every stored endpoint site.

    *sites* is ``endpoint_features/endpoint_sites.csv`` (one trajectory). Ring
    sites are named by the GSA ring they coincide with (Ph, Py-eq, Py-pole, or
    the R1/R2/R3 aryl). Atom sites are the R1/R2/R3 substituent carbon (methyl
    or the para C–H), the Ph para carbon, or the N-methyl carbon of one Py⁺.
    """
    from .murata_d1 import canonical_role_atoms_mda

    roles = canonical_role_atoms_mda(universe, monomer_selections)
    if "traj_id" in sites.columns and len(sites):
        sites = sites[sites["traj_id"] == sites["traj_id"].iloc[0]]
    rows = []
    for mon in sorted(int(m) for m in roles["monomer"].unique()):
        sub = roles[roles["monomer"].astype(int) == mon].set_index("role")
        rings: dict[str, set[int]] = {}
        for role, name in (("ph", "Ph"), ("py_eq", "Py-eq"), ("py_pole", "Py-pole"), ("r1_ring", "R1 aryl")):
            rings[name] = _ids(sub.loc[role, "atom_ids"])
        atoms: dict[int, str] = {}
        for role, name in (("r1", "R1"), ("r2", "R2"), ("r3", "R3")):
            rec = sub.loc[role]
            subst = int(rec["subst_mda_id"])
            methyl = bool(rec["methyl"])
            # For R=H the substituent atom is the ipso ring carbon itself.
            ring = _ids(rec["atom_ids"]) - ({subst} if methyl else set())
            if name != "R1":
                rings[f"{name} aryl"] = ring
            atoms[subst] = f"{name} CH3" if methyl else f"{name} ipso C–H"
        atoms[int(next(iter(_ids(sub.loc["ph_para", "atom_ids"]))))] = "Ph para C"
        for c in _bonded_carbons(universe, rings["Py-eq"]):
            atoms.setdefault(c, "N-CH3 (Py-eq)")
        for c in _bonded_carbons(universe, rings["Py-pole"]):
            atoms.setdefault(c, "N-CH3 (Py-pole)")
        hull = sites[sites["monomer"].astype(int) == mon]
        for rec in hull.itertuples(index=False):
            have = _ids(rec.atom_ids)
            if len(have) == 1:
                role = atoms.get(next(iter(have)), "atom ?")
            else:
                overlap = {name: len(have & ring) / max(len(have), 1) for name, ring in rings.items()}
                name, frac = max(overlap.items(), key=lambda kv: kv[1])
                role = f"{name} ring" if frac >= 0.99 else "ring ?"
            rows.append(
                {
                    "monomer": mon,
                    "site_index": int(rec.site_index),
                    "kind": str(rec.kind),
                    "role": role,
                    "atom_ids": " ".join(str(a) for a in sorted(have)),
                }
            )
    return pd.DataFrame(rows)


def site_role_names(roles: pd.DataFrame) -> dict[int, str]:
    """``site_index → role`` when every monomer agrees (raises otherwise)."""
    out: dict[int, str] = {}
    for site, part in roles.groupby("site_index"):
        names = set(part["role"].astype(str))
        if len(names) != 1:
            raise ValueError(f"site {site} has different roles across monomers: {sorted(names)}")
        out[int(site)] = names.pop()
    return out
