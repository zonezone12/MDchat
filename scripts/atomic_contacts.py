#!/usr/bin/env python3
"""Atom-level metastructures of the six GSA cubes, read from one broken edge.

Every 1 ps motif frame gives the six pole cation–π, six equatorial cation–π
and six d1/d2 distances by monomer pair. The six contact-graph automorphisms
relabel a frame so that its broken belt edge sits at E0 = (M0 R2, M4 R3)
(``src/ChangepointAnalysis/atomic_contacts.py``). Thresholds are Murata's:
a cation–π is open at ≥ 6.5 Å, d1 is long at ≥ 7.0 Å. Event timing uses
hysteresis instead, so a contact must reach the other core (π < 5.0 Å,
d1 < 5.5 Å) before it counts as closed again.

Outputs under ``output/atomic_contacts/``:

- ``patterns.csv``: canonical open/long patterns inside each Murata class
  (and in all frames with exactly one long d1);
- ``class_profile.csv``: open fraction and mean distance of each
  edge-relative contact per class;
- ``cluster_contacts.csv`` / ``cluster_patterns.csv``: the same per
  selected-k cluster, in the cluster's own monomer labels;
- ``edge_events.csv``, ``edge_event_order.csv``, ``edge_event_paths.csv``:
  for each d1 opening or closing, when every contact of that edge switched,
  and the order of the two edge donors within that long-d1 stretch;
- ``change_contacts.csv``: contact states 100 ps either side of each
  segment-flow cluster change;
- ``site_roles.csv``, ``endpoint_contact_r.csv``, ``marker_contacts.csv``:
  chemical names of the hull sites, Pearson r of each site pair with each
  contact, and the contact that each cluster's top site pairs track.

Example
-------
python scripts/atomic_contacts.py
python scripts/atomic_contacts.py --cubes BMHpM BMHpH --skip-endpoint
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ChangepointAnalysis import atomic_contacts as ac
from src.ChangepointAnalysis.assembly_qc import assembly_qc_failures, scan_assembly_qc_dir
from src.ChangepointAnalysis.cluster_k_diagnostics import (
    load_segments_at_k,
    load_selected_k,
    resolve_endpoint_features_dir,
)
from src.ChangepointAnalysis.feature_groups import resolve_features_csv
from src.ChangepointAnalysis.metastable_catalog import DEFAULT_D1_EDGES, DEFAULT_POLE_EDGES, pair_relation
from src.ChangepointAnalysis.murata_criteria import classify_murata_metastructure_columns
from src.ChangepointAnalysis.murata_d1 import parse_site_pair_feature
from src.ChangepointAnalysis.murata_rmsd import discover_motif_rmsd_csvs_by_cube
from src.ChangepointAnalysis.reporting import endpoint_changepoints_dir
from src.utils.run_log import RunContext

CUBES = ("BMMpM", "BMHpM", "BHHpM", "BMMpH", "BMHpH", "BHHpH")
MURATA_NAME = {"BMMpM": "1₆", "BMHpM": "2₆", "BHHpM": "3₆"}
CLASSES = ("A", "B", "C1", "C2", "other")
ONE_LONG = "one long d1"
POLE_CLOSED_BELOW = 5.0
CHANGE_WINDOW_PS = 100
MIN_EVENT_DWELL_PS = 20
EVENT_DWELLS_PS = (MIN_EVENT_DWELL_PS, 100)
PATTERN_MIN_PCT = 0.5
PATTERNS_PER_GROUP = 10
MARKERS_PER_CLUSTER = 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Atom-level contacts per Murata class, cluster and d1 event.")
    p.add_argument("--output-root", type=Path, default=ROOT / "output")
    p.add_argument("--out-dir", type=Path, default=ROOT / "output" / "atomic_contacts")
    p.add_argument(
        "--catalog-dir",
        type=Path,
        default=ROOT / "output" / "metastable_structures_physical_k",
    )
    p.add_argument(
        "--k-selected",
        type=Path,
        default=ROOT / "output" / "endpoint_cluster_physical_k_own_elbow" / "physical_k_selected.csv",
    )
    p.add_argument("--traj-dir", type=Path, default=ROOT / "traj")
    p.add_argument("--cubes", nargs="*", default=list(CUBES))
    p.add_argument("--skip-endpoint", action="store_true", help="Skip the endpoint site-pair correlation")
    return p.parse_args()


def _signatures():
    path = ROOT / "scripts" / "plot_contact_signatures.py"
    spec = importlib.util.spec_from_file_location("plot_contact_signatures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip(traj_id: str, cube: str) -> str:
    text = str(traj_id)
    return text[len(cube) + 1 :] if text.startswith(f"{cube}_") else text


def load_runs(output_root: Path, cube: str) -> dict[str, dict[str, np.ndarray]]:
    """Contact distances per run, in ``ac.PAIRS`` order; assembly-QC failures dropped."""
    failed = {_strip(t, cube) for t in assembly_qc_failures(scan_assembly_qc_dir(output_root / "gsa_features_by_cube" / cube))}
    runs: dict[str, dict[str, np.ndarray]] = {}
    for path in discover_motif_rmsd_csvs_by_cube(output_root, cubes=[cube]).get(cube, []):
        cols = ac.motif_contact_columns(pd.read_csv(path, nrows=0).columns)
        use = ["traj_id", "frame", "n_guest_inside_cavity", *[c for kind in ac.KINDS for c in cols[kind]]]
        df = pd.read_csv(path, usecols=use).sort_values("frame")
        tid = str(df["traj_id"].iloc[0])
        if _strip(tid, cube) in failed:
            continue
        guest = df["n_guest_inside_cavity"].to_numpy(dtype=float)
        runs[tid] = {
            "frame": df["frame"].to_numpy(dtype=np.int64),
            "apo": np.isfinite(guest) & (guest < 1),
            **{kind: df[cols[kind]].to_numpy(dtype=float) for kind in ac.KINDS},
        }
    return runs


def paint_clusters(frames: np.ndarray, segs: pd.DataFrame) -> np.ndarray:
    """Cluster label per 1 ps frame; a gap of at most 5 ps keeps the previous label."""
    labels = np.full(len(frames), -1, dtype=int)
    index = {int(f): i for i, f in enumerate(frames)}
    bounds = [
        (int(r.start_frame), int(r.end_frame), int(r.cluster_label))
        for r in segs.sort_values(["start_frame", "segment_id"]).itertuples(index=False)
    ]
    for i, (start, end, lab) in enumerate(bounds):
        hi = end
        if i + 1 < len(bounds) and 0 < bounds[i + 1][0] - end <= 5:
            hi = bounds[i + 1][0] - 1
        for frame in range(start, hi + 1):
            j = index.get(frame)
            if j is not None:
                labels[j] = lab
    return labels


def stack(runs: dict[str, dict[str, np.ndarray]], key: str) -> np.ndarray:
    return np.concatenate([run[key] for run in runs.values()], axis=0)


def murata_labels(pole: np.ndarray, d1: np.ndarray) -> np.ndarray:
    return classify_murata_metastructure_columns(
        (pole >= ac.POLE_OPEN_A).sum(axis=1), (d1 >= ac.D1_LONG_A).sum(axis=1)
    )


def pattern_rows(cube: str, scope: str, group: str, codes: np.ndarray, n_scope: int) -> list[dict]:
    rows = []
    counts = Counter(codes.tolist())
    n_group = int(codes.size)
    for rank, (code, n) in enumerate(counts.most_common(), start=1):
        pct = 100.0 * n / n_group
        if rank > PATTERNS_PER_GROUP and pct < PATTERN_MIN_PCT:
            break
        rows.append(
            {
                "cohort": cube,
                "guest_filter": scope,
                "group": group,
                "rank": rank,
                "pattern": ac.pattern_tag(int(code)),
                "description": ac.describe_pattern(int(code)),
                "n_frames": int(n),
                "pct_of_group": pct,
                "pct_of_frames": 100.0 * n / max(n_scope, 1),
                "n_group": n_group,
            }
        )
    return rows


def profile_rows(cube: str, scope: str, group: str, moved: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    n = int(moved["pole"].shape[0])
    for kind in ac.KINDS:
        values = moved[kind]
        line = {"pole": ac.POLE_OPEN_A, "eq": ac.EQ_OPEN_A, "d1": ac.D1_LONG_A}.get(kind)
        for k in range(6):
            col = values[:, k]
            rows.append(
                {
                    "cohort": cube,
                    "guest_filter": scope,
                    "group": group,
                    "n_frames": n,
                    "kind": kind,
                    "index": k,
                    "role": ac.ROLES[kind][k],
                    "canonical": f"{'PQEE'[ac.KINDS.index(kind)]}{k}" if kind != "d2" else f"d2 E{k}",
                    "pct_open": 100.0 * float(np.mean(col >= line)) if line is not None and n else float("nan"),
                    "mean_A": float(np.nanmean(col)) if n else float("nan"),
                    "median_A": float(np.nanmedian(col)) if n else float("nan"),
                }
            )
    return rows


def patterns_and_profiles(cube: str, runs: dict) -> tuple[list[dict], list[dict], np.ndarray, np.ndarray]:
    arrays = {kind: stack(runs, kind) for kind in ac.KINDS}
    apo = stack(runs, "apo")
    labels = murata_labels(arrays["pole"], arrays["d1"])
    canon, _, moved = ac.canonicalize_frames(arrays)
    one_long = (arrays["d1"] >= ac.D1_LONG_A).sum(axis=1) == 1
    pattern_out, profile_out = [], []
    for scope, mask in (("apo", apo), ("all", np.ones_like(apo))):
        n_scope = int(mask.sum())
        for group in (*CLASSES, ONE_LONG):
            sel = mask & (one_long if group == ONE_LONG else labels == group)
            if not sel.any():
                continue
            pattern_out.extend(pattern_rows(cube, scope, group, canon[sel], n_scope))
            profile_out.extend(profile_rows(cube, scope, group, {k: v[sel] for k, v in moved.items()}))
    return pattern_out, profile_out, labels, canon


def cluster_tables(
    cube: str,
    runs: dict,
    painted: dict[str, np.ndarray],
    labels: np.ndarray,
    canon: np.ndarray,
    ticks: dict[int, str],
) -> tuple[list[dict], list[dict]]:
    arrays = {kind: stack(runs, kind) for kind in ac.KINDS}
    apo = stack(runs, "apo")
    cluster = np.concatenate([painted[tid] for tid in runs])
    contact_rows, pattern_out = [], []
    for lab in sorted(set(cluster[cluster >= 0].tolist())):
        sel = cluster == lab
        n = int(sel.sum())
        row = {
            "cohort": cube,
            "cluster_label": int(lab),
            "tick": ticks.get(int(lab), str(lab)),
            "n_frames": n,
            "pct_apo": 100.0 * float(apo[sel].mean()),
        }
        for cls in CLASSES:
            row[f"pct_{cls}"] = 100.0 * float(np.mean(labels[sel] == cls))
        long_share = (arrays["d1"][sel] >= ac.D1_LONG_A).mean(axis=0)
        top = int(np.argmax(long_share))
        row["top_long_edge"] = ac.contact_label("d1", top).removeprefix("d1 ")
        row["pct_top_long_edge"] = 100.0 * float(long_share[top])
        for kind in ac.KINDS:
            line = {"pole": ac.POLE_OPEN_A, "eq": ac.EQ_OPEN_A, "d1": ac.D1_LONG_A}.get(kind)
            for k in range(6):
                col = arrays[kind][sel, k]
                name = ac.contact_label(kind, k)
                if line is not None:
                    row[f"pct_open {name}"] = 100.0 * float(np.mean(col >= line))
                row[f"mean {name}"] = float(np.nanmean(col))
        contact_rows.append(row)
        for rec in pattern_rows(cube, "all", f"cluster {lab}", canon[sel], n):
            rec["cluster_label"] = int(lab)
            rec["tick"] = ticks.get(int(lab), str(lab))
            pattern_out.append(rec)
    return contact_rows, pattern_out


def edge_events(cube: str, runs: dict, painted: dict[str, np.ndarray]) -> list[dict]:
    """One row per d1 core switch, with every edge-relative contact's switch lag."""
    rows = []
    for tid, run in runs.items():
        frames = run["frame"]
        d1_state = ac.core_states(run["d1"], ac.D1_CLOSED_A, ac.D1_LONG_A)
        pole_state = ac.core_states(run["pole"], POLE_CLOSED_BELOW, ac.POLE_OPEN_A)
        eq_state = ac.core_states(run["eq"], POLE_CLOSED_BELOW, ac.EQ_OPEN_A)
        labels = painted.get(tid, np.full(len(frames), -1))
        for edge in range(6):
            opens, closes = ac.switches(d1_state[:, edge])
            if opens.size == 0 and closes.size == 0:
                continue
            g = ac.perm_to_edge0(edge)
            states = {
                "pole": ac.relabel(pole_state, g, "pole"),
                "eq": ac.relabel(eq_state, g, "eq"),
                "d1": ac.relabel(d1_state, g, "d1"),
            }
            sw = {kind: [ac.switches(states[kind][:, k]) for k in range(6)] for kind in ("pole", "eq")}
            all_switches = np.sort(np.concatenate([opens, closes]))
            for t in all_switches:
                to_open = bool(d1_state[t, edge] == 1)
                k = np.searchsorted(all_switches, t)
                prev = all_switches[k - 1] if k > 0 else 0
                nxt = all_switches[k + 1] if k + 1 < len(all_switches) else len(frames)
                row = {
                    "cohort": cube,
                    "traj_id": tid,
                    "edge": edge,
                    "edge_label": ac.contact_label("d1", edge).removeprefix("d1 "),
                    "event": "open" if to_open else "close",
                    "frame": int(frames[t]),
                    "dwell_before_ps": int(t - prev),
                    "dwell_after_ps": int(nxt - t),
                    "before_censored": bool(k == 0),
                    "after_censored": bool(k + 1 >= len(all_switches)),
                    "apo": bool(run["apo"][t]),
                    "cluster_before": int(labels[max(t - 1, 0)]),
                    "cluster_after": int(labels[t]),
                    "n_long_other": int(states["d1"][t, 1:].sum()),
                }
                for kind in ("pole", "eq"):
                    for c in range(6):
                        on, off = sw[kind][c]
                        tag = f"{'P' if kind == 'pole' else 'Q'}{c}"
                        row[f"{tag}_state"] = int(states[kind][t, c])
                        row[f"{tag}_lag_ps"] = ac.switch_lag(on, off, states[kind][:, c], int(t), to_open=to_open)
                for c in range(1, 6):
                    row[f"E{c}_state"] = int(states["d1"][t, c])
                rows.append(row)
    return rows


def _path_label(row: pd.Series, to_open: bool) -> str:
    """Order of the two edge donors (P4 R3 end, P0 R2 end) and d1 within one long-d1 stretch."""
    in_episode = {
        c: bool(
            ac.open_in_episode(
                row[f"{c}_lag_ps"], row[f"{c}_state"], row["dwell_before_ps"], row["dwell_after_ps"], to_open=to_open
            )
        )
        for c in ("P4", "P0")
    }
    r3_open, r2_open = row["P4_state"] == 1, row["P0_state"] == 1
    if to_open:
        if r3_open and r2_open:
            r3, r2 = row["P4_lag_ps"], row["P0_lag_ps"]
            if r3 < r2:
                return "R3 donor, R2 donor, then d1 (open)"
            if r2 < r3:
                return "R2 donor, R3 donor, then d1 (open)"
            return "both donors same ps, then d1 (open)"
        if r3_open:
            return "R3 donor, d1, then R2 donor (open)" if in_episode["P0"] else "R3 donor alone (open)"
        if r2_open:
            return "R2 donor, d1, then R3 donor (open)" if in_episode["P4"] else "R2 donor alone (open)"
        return "d1 before both donors (open)"
    if not r3_open:
        return "R3 donor closed before d1 (close)"
    if r2_open:
        return "d1 before both donors (close)"
    return "R2 donor, d1, then R3 donor (close)" if in_episode["P0"] else "R3 donor alone (close)"


def event_summaries(events: pd.DataFrame, min_dwell: int = MIN_EVENT_DWELL_PS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per cube and event kind: lag quantiles for each contact, and donor order shares.

    Only single-edge switches are kept (no other d1 long), with at least
    *min_dwell* ps in the old d1 state and in the new one. ``pct_open_in_episode``
    and the lag quantiles count a contact only when it is open at some frame of
    the long-d1 stretch next to the switch (``atomic_contacts.open_in_episode``).
    """
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()
    keep = events[
        (events["dwell_before_ps"] >= min_dwell)
        & (events["dwell_after_ps"] >= min_dwell)
        & (events["n_long_other"] == 0)
    ]
    order_rows, path_rows = [], []
    for (cube, event), part in keep.groupby(["cohort", "event"], sort=False):
        to_open = event == "open"
        target = 1 if to_open else 0
        for kind, prefix, roles in (("pole", "P", ac.POLE_ROLES), ("eq", "Q", ac.EQ_ROLES)):
            for c in range(6):
                lag = part[f"{prefix}{c}_lag_ps"].to_numpy(dtype=float)
                state = part[f"{prefix}{c}_state"].to_numpy()
                done = state == target
                finite = np.isfinite(lag)
                in_episode = ac.open_in_episode(
                    lag,
                    state,
                    part["dwell_before_ps"].to_numpy(dtype=float),
                    part["dwell_after_ps"].to_numpy(dtype=float),
                    to_open=to_open,
                )
                episode_lag = lag[in_episode & finite]
                order_rows.append(
                    {
                        "cohort": cube,
                        "event": event,
                        "min_dwell_ps": int(min_dwell),
                        "n_events": int(len(part)),
                        "kind": kind,
                        "canonical": f"{prefix}{c}",
                        "role": roles[c],
                        "pct_switched_by_d1": 100.0 * float(done.mean()),
                        "pct_switched_within_100ps_before": 100.0 * float(np.mean(done & (lag >= -100))),
                        "pct_switched_within_100ps_after": 100.0 * float(np.mean(~done & finite & (lag <= 100))),
                        "pct_open_in_episode": 100.0 * float(in_episode.mean()),
                        "median_lag_ps": float(np.median(episode_lag)) if episode_lag.size else float("nan"),
                        "q25_lag_ps": float(np.percentile(episode_lag, 25)) if episode_lag.size else float("nan"),
                        "q75_lag_ps": float(np.percentile(episode_lag, 75)) if episode_lag.size else float("nan"),
                    }
                )
        paths = part.apply(_path_label, axis=1, to_open=to_open)
        for label, n in paths.value_counts().items():
            path_rows.append(
                {
                    "cohort": cube,
                    "event": event,
                    "min_dwell_ps": int(min_dwell),
                    "path": label,
                    "n_events": int(n),
                    "pct": 100.0 * n / len(part),
                    "n_total": int(len(part)),
                    "n_runs": int(part["traj_id"].nunique()),
                }
            )
    return pd.DataFrame(order_rows), pd.DataFrame(path_rows)


def change_rows(cube: str, runs: dict, segs: pd.DataFrame, ticks: dict[int, str]) -> list[dict]:
    """Open fractions 100 ps before and after each cluster change, in monomer labels."""
    lines = {"pole": ac.POLE_OPEN_A, "eq": ac.EQ_OPEN_A, "d1": ac.D1_LONG_A}
    acc: dict[tuple[int, int], dict] = {}
    for tid, part in segs.groupby("traj_id", sort=False):
        run = runs.get(str(tid))
        if run is None:
            continue
        index = {int(f): i for i, f in enumerate(run["frame"])}
        ordered = part.sort_values(["start_frame", "segment_id"]).to_dict("records")
        for prev, nxt in zip(ordered, ordered[1:]):
            if int(prev["cluster_label"]) == int(nxt["cluster_label"]):
                continue
            if not 0 < int(nxt["start_frame"]) - int(prev["end_frame"]) <= 5:
                continue
            t = index.get(int(nxt["start_frame"]))
            if t is None:
                continue
            lo = index.get(max(int(prev["start_frame"]), int(nxt["start_frame"]) - CHANGE_WINDOW_PS), 0)
            hi = index.get(min(int(nxt["end_frame"]), int(nxt["start_frame"]) + CHANGE_WINDOW_PS - 1), t)
            key = (int(prev["cluster_label"]), int(nxt["cluster_label"]))
            slot = acc.setdefault(key, {"n": 0, "before": {}, "after": {}})
            slot["n"] += 1
            for kind, line in lines.items():
                before = (run[kind][lo:t] >= line).mean(axis=0)
                after = (run[kind][t : hi + 1] >= line).mean(axis=0)
                for k in range(6):
                    name = ac.contact_label(kind, k)
                    slot["before"].setdefault(name, []).append(float(before[k]))
                    slot["after"].setdefault(name, []).append(float(after[k]))
    rows = []
    for (src, dst), slot in sorted(acc.items()):
        for name in slot["before"]:
            b = float(np.mean(slot["before"][name]))
            a = float(np.mean(slot["after"][name]))
            rows.append(
                {
                    "cohort": cube,
                    "from_cluster": src,
                    "to_cluster": dst,
                    "from_tick": ticks.get(src, str(src)),
                    "to_tick": ticks.get(dst, str(dst)),
                    "n_changes": int(slot["n"]),
                    "contact": name,
                    "pct_open_before": 100.0 * b,
                    "pct_open_after": 100.0 * a,
                    "delta_pct": 100.0 * (a - b),
                }
            )
    return rows


def site_roles(cube: str, traj_dir: Path, sites_path: Path) -> pd.DataFrame:
    import MDAnalysis as mda

    from src.utils.gsa_selections import resolve_selections

    u = mda.Universe(str(traj_dir / f"{cube}_ca.prmtop"))
    sels = resolve_selections(u, gsa_resname="MOL", n_monomers=6, auto_tooth=False)
    roles = ac.hull_site_roles(u, sels.monomer_selections, pd.read_csv(sites_path))
    roles.insert(0, "cohort", cube)
    return roles


def endpoint_contact_r(cube: str, runs: dict, features_dir: Path) -> pd.DataFrame:
    """Pearson r of every endpoint site pair with every contact distance, over all 5 ps frames."""
    contacts = [(kind, k) for kind in ac.KINDS for k in range(6)]
    sums = None
    features: list[str] = []
    n_total = 0
    for tid, run in runs.items():
        path = resolve_features_csv(features_dir, tid)
        if path is None:
            continue
        header = pd.read_csv(path, nrows=0).columns
        if not features:
            features = [c for c in header if parse_site_pair_feature(c) is not None]
        df = pd.read_csv(path, usecols=["frame", *features])
        index = {int(f): i for i, f in enumerate(run["frame"])}
        rows = np.array([index.get(int(f), -1) for f in df["frame"]])
        ok = rows >= 0
        x = df.loc[ok, features].to_numpy(dtype=float)
        y = np.column_stack([run[kind][rows[ok], k] for kind, k in contacts])
        good = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
        x, y = x[good], y[good]
        part = (x.sum(0), (x * x).sum(0), y.sum(0), (y * y).sum(0), x.T @ y, len(x))
        sums = part if sums is None else tuple(a + b for a, b in zip(sums, part))
        n_total += len(x)
    if sums is None:
        return pd.DataFrame()
    sx, sxx, sy, syy, sxy, n = sums
    cov = n * sxy - np.outer(sx, sy)
    var_x = n * sxx - sx * sx
    var_y = n * syy - sy * sy
    r = cov / np.sqrt(np.outer(var_x, var_y))
    out = pd.DataFrame(r, columns=[ac.contact_label(kind, k) for kind, k in contacts])
    out.insert(0, "feature", features)
    out.insert(1, "n_frames", int(n_total))
    return out


def _site_name(roles: dict[int, str], mon: int, site: int) -> str:
    return f"M{mon} {roles.get(site, f'S{site}')}"


def marker_rows(
    cube: str,
    k: int,
    ranking: pd.DataFrame,
    r_table: pd.DataFrame,
    roles: dict[int, str],
    ticks: dict[int, str],
) -> list[dict]:
    """Top site pairs of each cluster, named chemically, with the contact they follow."""
    work = ranking[ranking["feature_kind"].astype(str) == "site_pair"].copy()
    work["abs_d"] = work["cohens_d_best"].abs()
    pole = {frozenset(p) for p in DEFAULT_POLE_EDGES}
    belt = {frozenset(p) for p in DEFAULT_D1_EDGES}
    r_index = r_table.set_index("feature") if not r_table.empty else None
    contact_cols = [c for c in r_table.columns if c not in ("feature", "n_frames")]
    rows = []
    for lab, part in work.groupby("best_cluster"):
        part = part.sort_values(["eta_squared", "abs_d"], ascending=[False, False]).head(MARKERS_PER_CLUSTER)
        for rank, rec in enumerate(part.itertuples(index=False), start=1):
            row = {
                "cohort": cube,
                "k": int(k),
                "cluster_label": int(lab),
                "tick": ticks.get(int(lab), str(lab)),
                "rank_in_cluster": rank,
                "endpoint_label": rec.endpoint_label,
                "site_i": _site_name(roles, int(rec.monomer_i), int(rec.site_i)),
                "site_j": _site_name(roles, int(rec.monomer_j), int(rec.site_j)),
                "pair_relation": pair_relation(int(rec.monomer_i), int(rec.monomer_j), pole, belt),
                "eta_squared": float(rec.eta_squared),
                "cohens_d_best": float(rec.cohens_d_best),
                "direction": "longer" if float(rec.cohens_d_best) > 0 else "shorter",
            }
            if r_index is not None and rec.feature in r_index.index:
                scores = r_index.loc[rec.feature, contact_cols].astype(float)
                ordered = scores.abs().sort_values(ascending=False)
                for j, name in enumerate(ordered.index[:2], start=1):
                    row[f"contact_{j}"] = name
                    row[f"r_{j}"] = float(scores[name])
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = load_selected_k(args.k_selected)
    catalog = Path(args.catalog_dir)
    clusters = pd.read_csv(catalog / "clusters_ranked.csv")
    symmetry = pd.read_csv(catalog / "all_cluster_symmetry.csv")
    belts = pd.read_csv(catalog / "min_share_0" / "segment_belt.csv")
    signatures = _signatures()
    tables: dict[str, list] = {
        name: []
        for name in (
            "patterns",
            "class_profile",
            "cluster_contacts",
            "cluster_patterns",
            "edge_events",
            "change_contacts",
            "site_roles",
            "endpoint_contact_r",
            "marker_contacts",
        )
    }
    with RunContext.from_namespace(args, name="atomic_contacts"):
        for cube in args.cubes:
            runs = load_runs(Path(args.output_root), cube)
            k = int(selected[cube])
            cp_dir = endpoint_changepoints_dir(Path(args.output_root), cube, own_elbow=True)
            segs = load_segments_at_k(cp_dir, k, group="endpoint")
            if "group" in segs.columns:
                segs = segs[segs["group"].astype(str) == "endpoint"]
            segs = segs.assign(traj_id=segs["traj_id"].astype(str))
            order, _ = signatures.panel_b_table(clusters, symmetry, belts, cube)
            ticks = {int(r.cluster_label): str(r.tick).replace("\n", " ") for r in order.itertuples(index=False)}
            painted = {
                tid: paint_clusters(run["frame"], segs[segs["traj_id"] == tid]) for tid, run in runs.items()
            }
            print(f"{cube}: {len(runs)} runs, k = {k}, {sum(len(r['frame']) for r in runs.values())} frames", flush=True)

            patterns, profile, labels, canon = patterns_and_profiles(cube, runs)
            tables["patterns"].extend(patterns)
            tables["class_profile"].extend(profile)
            contacts, cl_patterns = cluster_tables(cube, runs, painted, labels, canon, ticks)
            tables["cluster_contacts"].extend(contacts)
            tables["cluster_patterns"].extend(cl_patterns)
            tables["edge_events"].extend(edge_events(cube, runs, painted))
            tables["change_contacts"].extend(change_rows(cube, runs, segs, ticks))

            if args.skip_endpoint:
                continue
            features_dir = resolve_endpoint_features_dir(cp_dir)
            roles = site_roles(cube, Path(args.traj_dir), features_dir / "endpoint_sites.csv")
            tables["site_roles"].append(roles)
            r_table = endpoint_contact_r(cube, runs, features_dir)
            if not r_table.empty:
                named = r_table.copy()
                role_of = ac.site_role_names(roles)
                parsed = [parse_site_pair_feature(f) for f in named["feature"]]
                named.insert(1, "site_i", [_site_name(role_of, p[0], p[1]) for p in parsed])
                named.insert(2, "site_j", [_site_name(role_of, p[2], p[3]) for p in parsed])
                named.insert(0, "cohort", cube)
                tables["endpoint_contact_r"].append(named)
                ranking = pd.read_csv(
                    cp_dir / "clusters" / "endpoint" / "by_k" / f"k_{k:02d}" / "endpoint_pair_cluster_correlation.csv"
                )
                tables["marker_contacts"].extend(marker_rows(cube, k, ranking, r_table, role_of, ticks))

        events = pd.DataFrame(tables.pop("edge_events"))
        events.to_csv(out_dir / "edge_events.csv", index=False)
        summaries = [event_summaries(events, dwell) for dwell in EVENT_DWELLS_PS]
        pd.concat([s[0] for s in summaries], ignore_index=True).to_csv(out_dir / "edge_event_order.csv", index=False)
        pd.concat([s[1] for s in summaries], ignore_index=True).to_csv(out_dir / "edge_event_paths.csv", index=False)
        for name, rows in tables.items():
            if not rows:
                continue
            frame = pd.concat(rows, ignore_index=True) if isinstance(rows[0], pd.DataFrame) else pd.DataFrame(rows)
            frame.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
