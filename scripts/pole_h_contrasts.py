#!/usr/bin/env python3
"""Pole-H cubes against their pole-methyl partners, in contact states that split Murata's classes.

BMMpH, BMHpH and BHHpH differ from BMMpM (1₆), BMHpM (2₆) and BHHpM (3₆) only in R1, the
pole substituent. Every 1 ps frame gets a state from how many pole cation–π contacts are
open on each pole and how many d1 are long (``ac.pole_contact_states``), which splits
Murata's C1, C2 and "other" by whether the open contacts sit one per pole or two on one
pole. Openings, stretches and closings use the hysteresis paths of ``ac.core_states``.
First openings and belt-edge breaks are counted from frames with no iodide in the cavity
(apo, the frames of the state shares); the pole-H cubes hold the guest longer, and a closed
cage with the guest inside rarely opens, so its rate is a separate row.

Each statistic is compared two ways: pooled over runs, with a 95% interval from resampling
runs, and run by run, with a two-sided Mann–Whitney test on the per-run values. Runs that
keep a whole pole open in at least ``--whole-pole-share`` of their frames are listed, and
the contrasts are repeated without them.

Writes, under ``--out-dir``:

- ``per_run.csv``: frames per state, first openings, belt-edge breaks and repairs, and the after-closing window, per run;
- ``contact_states.csv``: share of apo and of all frames in each state, per cube;
- ``contrasts.csv``: pole-H against pole-methyl for every statistic;
- ``first_donor_fates.csv``: one row per first pole contact to open from a closed cage, with how
  far its Py+ moves from the Ph while it is the only open contact (centroid distance, median and farthest);
- ``edge_steps.csv``: one row per pair of consecutive single-long-edge stretches;
- ``cluster_states.csv``: states per Ward cluster, at the selected k and at the partner's k;
- ``whole_pole_runs.csv``: runs with a whole pole open, with the replica-isolation record.

Example:
  python scripts/pole_h_contrasts.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ChangepointAnalysis import atomic_contacts as ac
from src.ChangepointAnalysis.cluster_k_diagnostics import load_segments_at_k, load_selected_k
from src.ChangepointAnalysis.reporting import endpoint_changepoints_dir
from src.utils.run_log import RunContext

PARTNER = {"BMMpH": "BMMpM", "BMHpH": "BMHpM", "BHHpH": "BHHpM"}
CUBES = ("BMMpM", "BMMpH", "BMHpM", "BMHpH", "BHHpM", "BHHpH")
LOOSE = ("one per pole", "lifted")
MIN_STRETCH_PS = 20
AFTER_PS = 100

STATISTICS: tuple[tuple[str, str, str, float], ...] = (
    *((f"% apo frames: {s}", f"apo {s}", "n_apo", 100.0) for s in ac.CONTACT_STATES if s != "other"),
    ("% apo frames: loose cage (one per pole or lifted)", "apo loose cage", "n_apo", 100.0),
    ("% apo frames: a whole pole open", "apo whole pole", "n_apo", 100.0),
    ("% of frames with iodide in the cavity", "guest frames", "n_frames", 100.0),
    ("first openings per ns of closed cage", "openings", "closed core frames", 1000.0),
    ("first openings per ns of closed empty cage", "empty openings", "closed empty frames", 1000.0),
    ("first openings per ns of closed guest-filled cage", "filled openings", "closed filled frames", 1000.0),
    ("% of first openings from an empty cage that close alone", "empty openings closing alone", "empty openings", 100.0),
    ("% of first openings from an empty cage joined by the edge partner donor", "empty openings joined by edge partner", "empty openings", 100.0),
    ("% of first openings from an empty cage with the gated edge long", "empty openings with half hinge", "empty openings", 100.0),
    ("edge breaks per ns of intact empty belt", "empty breaks", "intact empty frames", 1000.0),
    ("edge repairs per ns of broken empty belt", "empty repairs", "broken empty frames", 1000.0),
    ("% of the 100 ps after a stretch closes in a loose cage", "after-closing loose", "after-closing frames", 100.0),
)
OPENING_STATISTICS: tuple[tuple[str, str], ...] = (
    ("median dwell of a first opening from an empty cage (ps)", "dwell"),
    ("median Py+–Ph distance during a first opening from an empty cage (A)", "median_A"),
    ("median farthest Py+–Ph distance in a first opening from an empty cage (A)", "farthest_A"),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pole-H against pole-methyl cubes in orientation-free contact states.")
    p.add_argument("--output-root", type=Path, default=ROOT / "output")
    p.add_argument("--out-dir", type=Path, default=ROOT / "output" / "pole_h_contrasts")
    p.add_argument("--catalog-dir", type=Path, default=ROOT / "output" / "metastable_structures_physical_k")
    p.add_argument(
        "--k-selected",
        type=Path,
        default=ROOT / "output" / "endpoint_cluster_physical_k_own_elbow" / "physical_k_selected.csv",
    )
    p.add_argument(
        "--replica-outliers",
        type=Path,
        default=ROOT / "output" / "replica_outliers" / "replica_outliers.csv",
        help="Section 8 table of runs isolated by clustering",
    )
    p.add_argument("--whole-pole-share", type=float, default=0.10, help="Run share with a whole pole open that marks a loosened run")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _segments(cp_dir: Path, k: int) -> pd.DataFrame:
    segs = load_segments_at_k(cp_dir, k, group="endpoint")
    if "group" in segs.columns:
        segs = segs[segs["group"].astype(str) == "endpoint"]
    return segs.assign(traj_id=segs["traj_id"].astype(str))


def edge_steps(cube: str, tid: str, stretches, ps: np.ndarray, nlong: np.ndarray, painted: np.ndarray) -> list[dict]:
    """Where each single-long-edge stretch sits relative to the one before it."""
    rows = []
    for (e, _, end), (f, start, _) in zip(stretches, stretches[1:]):
        g = ac.perm_to_edge0(e)
        role = int(ac.pair_image(g, "d1")[f])
        shared = {4: 4, 5: 0}.get(role)
        donor_open = np.nan
        if shared is not None:
            donor = int(np.flatnonzero(ac.pair_image(g, "pole") == shared)[0])
            donor_open = bool(ps[end - 1 : start + 1, donor].all())
        rows.append(
            {
                "cohort": cube,
                "traj_id": tid,
                "edge": ac.contact_label("d1", e),
                "next_edge": ac.contact_label("d1", f),
                "next_role": f"E{role}",
                "next_role_name": ac.D1_ROLES[role],
                "gap_ps": int(start - end),
                "through_short_belt": bool((nlong[end:start] == 0).any()),
                "shared_donor_open_throughout": donor_open,
                "same_cluster": bool(painted[end - 1] >= 0 and painted[end - 1] == painted[start]),
            }
        )
    return rows


def run_record(AC, cube: str, tid: str, run: dict, painted: np.ndarray):
    states = ac.pole_contact_states(run["pole"], run["d1"])
    hi, _ = ac.pole_open_counts(run["pole"])
    apo = np.asarray(run["apo"], dtype=bool)
    ps = ac.core_states(run["pole"], AC.POLE_CLOSED_BELOW, ac.POLE_OPEN_A)
    ds = ac.core_states(run["d1"], ac.D1_CLOSED_A, ac.D1_LONG_A)
    fates = ac.first_donor_fates(ps, ds)
    for f in fates:
        lifted = run["pole"][f["frame"] : f["frame"] + max(f["dwell"], 1), f["contact"]]
        f["median_A"] = float(np.nanmedian(lifted))
        f["farthest_A"] = float(np.nanmax(lifted))
    done = [f for f in fates if f["fate"] != "censored"]
    empty = [f for f in done if apo[f["frame"]]]
    stretches = ac.single_edge_stretches(ds, MIN_STRETCH_PS)
    nlong = ds.sum(axis=1)
    after_frames = after_loose = 0
    for _, _, end in stretches:
        if end < len(nlong) and nlong[end] == 0:
            window = states[end : end + AFTER_PS]
            after_frames += len(window)
            after_loose += int(np.isin(window, LOOSE).sum())
    rec = {"cohort": cube, "traj_id": tid, "n_frames": len(states), "n_apo": int(apo.sum()), "guest frames": int((~apo).sum())}
    for s in ac.CONTACT_STATES:
        rec[f"apo {s}"] = int(((states == s) & apo).sum())
        rec[f"all {s}"] = int((states == s).sum())
    rec["apo loose cage"] = int((np.isin(states, LOOSE) & apo).sum())
    rec["apo whole pole"] = int(((hi == 3) & apo).sum())
    rec["whole pole"] = int((hi == 3).sum())
    closed = (ps.sum(axis=1) == 0) & (nlong == 0)
    broken = nlong >= 1
    rec["closed core frames"] = int(closed.sum())
    rec["closed empty frames"] = int((closed & apo).sum())
    rec["closed filled frames"] = int((closed & ~apo).sum())
    rec["openings"] = len(done)
    rec["empty openings"] = len(empty)
    rec["filled openings"] = len(done) - len(empty)
    rec["empty openings closing alone"] = sum(f["fate"] == "closes" for f in empty)
    rec["empty openings joined by edge partner"] = sum(f["fate"] == "P0" for f in empty)
    rec["empty openings with half hinge"] = sum(f["half_hinge"] for f in empty)
    for _, key in OPENING_STATISTICS:
        rec[f"median empty opening {key}"] = float(np.median([f[key] for f in empty])) if empty else np.nan
    rec["intact empty frames"] = int((~broken & apo).sum())
    rec["broken empty frames"] = int((broken & apo).sum())
    rec["empty breaks"] = int((broken[1:] & ~broken[:-1] & apo[:-1]).sum())
    rec["empty repairs"] = int((~broken[1:] & broken[:-1] & apo[:-1]).sum())
    rec["after-closing frames"] = after_frames
    rec["after-closing loose"] = after_loose
    fate_rows = [{"cohort": cube, "traj_id": tid, **f, "apo": bool(apo[f["frame"]])} for f in fates]
    per_opening = {key: [f[key] for f in empty] for _, key in OPENING_STATISTICS}
    return rec, fate_rows, edge_steps(cube, tid, stretches, ps, nlong, painted), per_opening


def cluster_state_rows(AC, cube: str, k: int, k_selected: int, runs: dict, segs: pd.DataFrame, ticks: dict):
    painted = {tid: AC.paint_clusters(run["frame"], segs[segs["traj_id"] == tid]) for tid, run in runs.items()}
    cl = np.concatenate([painted[t] for t in runs])
    states = np.concatenate([ac.pole_contact_states(r["pole"], r["d1"]) for r in runs.values()])
    d1 = np.concatenate([r["d1"] for r in runs.values()])
    traj = np.concatenate([np.full(len(r["frame"]), t, dtype=object) for t, r in runs.items()])
    lifted = states == "lifted"
    rows = []
    for lab in sorted(set(cl[cl >= 0].tolist())):
        sel = cl == lab
        long_share = (d1[sel] >= ac.D1_LONG_A).mean(axis=0)
        order = np.argsort(long_share)[::-1]
        hit = lifted & sel
        row = {
            "cohort": cube,
            "k": k,
            "selected_k": k == k_selected,
            "cluster_label": int(lab),
            "tick": ticks.get(int(lab), "") if k == k_selected else "",
            "pct_frames": 100.0 * float(sel.mean()),
            "n_runs": len(set(traj[sel])),
            "top_long_edge": ac.contact_label("d1", int(order[0])).removeprefix("d1 "),
            "pct_top_long_edge": 100.0 * float(long_share[order[0]]),
            "pct_second_long_edge": 100.0 * float(long_share[order[1]]),
        }
        for s in ac.CONTACT_STATES:
            row[f"pct {s}"] = 100.0 * float(np.mean(states[sel] == s))
        row["pct_of_cube_lifted"] = 100.0 * hit.sum() / max(int(lifted.sum()), 1)
        row["runs_with_lifted"] = len(set(traj[hit]))
        row["top_run_pct_of_lifted"] = (
            100.0 * pd.Series(traj[hit]).value_counts().iloc[0] / hit.sum() if hit.any() else np.nan
        )
        rows.append(row)
    return rows, painted


def _pooled(num: np.ndarray, den: np.ndarray, scale: float, draws: np.ndarray | None = None):
    if draws is None:
        return scale * num.sum() / den.sum() if den.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return scale * num[draws].sum(axis=1) / den[draws].sum(axis=1)


def _mannwhitney(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)


def _row(ph, pm, drop, name, va, vb, boot_diff, ra, rb) -> dict:
    return {
        "pole_h": ph,
        "pole_methyl": pm,
        "loosened_runs_dropped": drop,
        "statistic": name,
        "pooled_pole_methyl": va,
        "pooled_pole_h": vb,
        "pooled_difference": vb - va,
        "ci_low": float(np.nanpercentile(boot_diff, 2.5)),
        "ci_high": float(np.nanpercentile(boot_diff, 97.5)),
        "run_median_pole_methyl": float(np.median(ra)) if len(ra) else np.nan,
        "run_median_pole_h": float(np.median(rb)) if len(rb) else np.nan,
        "mannwhitney_p": _mannwhitney(ra, rb),
        "runs_nonzero_pole_methyl": int((ra > 0).sum()),
        "runs_nonzero_pole_h": int((rb > 0).sum()),
        "n_runs_pole_methyl": int(len(ra)),
        "n_runs_pole_h": int(len(rb)),
    }


def contrast_rows(per_run: pd.DataFrame, openings: dict, dropped: dict, n_boot: int, rng) -> list[dict]:
    rows = []
    for ph, pm in PARTNER.items():
        for drop in (False, True):
            if drop and not dropped.get(ph):
                continue
            a = per_run[per_run["cohort"] == pm]
            b = per_run[per_run["cohort"] == ph]
            if drop:
                b = b[~b["traj_id"].isin(dropped[ph])]
            draws_a = rng.integers(0, len(a), (n_boot, len(a)))
            draws_b = rng.integers(0, len(b), (n_boot, len(b)))
            for name, num, den, scale in STATISTICS:
                na, da = a[num].to_numpy(float), a[den].to_numpy(float)
                nb, db = b[num].to_numpy(float), b[den].to_numpy(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ra, rb = scale * na / da, scale * nb / db
                diff = _pooled(nb, db, scale, draws_b) - _pooled(na, da, scale, draws_a)
                rows.append(
                    _row(ph, pm, drop, name, _pooled(na, da, scale), _pooled(nb, db, scale), diff, ra[np.isfinite(ra)], rb[np.isfinite(rb)])
                )
            pooled_median = lambda lists, idx: float(np.median(np.concatenate([lists[i] for i in idx])))  # noqa: E731
            for name, key in OPENING_STATISTICS:
                la = [np.asarray(openings[(pm, t)][key], dtype=float) for t in a["traj_id"]]
                lb = [np.asarray(openings[(ph, t)][key], dtype=float) for t in b["traj_id"]]
                diff = np.array([pooled_median(lb, ib) - pooled_median(la, ia) for ia, ib in zip(draws_a, draws_b)])
                ra = a[f"median empty opening {key}"].dropna().to_numpy(float)
                rb = b[f"median empty opening {key}"].dropna().to_numpy(float)
                va, vb = pooled_median(la, range(len(la))), pooled_median(lb, range(len(lb)))
                rows.append(_row(ph, pm, drop, name, va, vb, diff, ra, rb))
    return rows


def contact_state_table(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cube, part in per_run.groupby("cohort", sort=False):
        for s in ac.CONTACT_STATES:
            rows.append(
                {
                    "cohort": cube,
                    "state": s,
                    "pct_apo": 100.0 * part[f"apo {s}"].sum() / part["n_apo"].sum(),
                    "pct_all": 100.0 * part[f"all {s}"].sum() / part["n_frames"].sum(),
                    "runs_with_state_apo": int((part[f"apo {s}"] > 0).sum()),
                    "n_runs": int(len(part)),
                }
            )
    return pd.DataFrame(rows)


def whole_pole_table(per_run: pd.DataFrame, outliers_csv: Path, share: float) -> pd.DataFrame:
    out = per_run.loc[per_run["whole pole"] > 0, ["cohort", "traj_id", "n_frames", "whole pole", "all lifted"]].copy()
    out["pct_whole_pole"] = 100.0 * out["whole pole"] / out["n_frames"]
    out["pct_lifted"] = 100.0 * out["all lifted"] / out["n_frames"]
    out["loosened"] = out["pct_whole_pole"] >= 100.0 * share
    if outliers_csv.is_file():
        flags = pd.read_csv(outliers_csv)
        keep = ["cohort", "traj_id", "kind", "rg_max_rank_of_all", "first_k_isolated", "isolated_at_selected_k"]
        out = out.merge(flags[[c for c in keep if c in flags.columns]], on=["cohort", "traj_id"], how="left")
    return out.drop(columns=["whole pole", "all lifted"]).sort_values("pct_whole_pole", ascending=False)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    AC = _script("atomic_contacts")
    signatures = _script("plot_contact_signatures")
    selected = load_selected_k(args.k_selected)
    catalog = Path(args.catalog_dir)
    clusters = pd.read_csv(catalog / "clusters_ranked.csv")
    symmetry = pd.read_csv(catalog / "all_cluster_symmetry.csv")
    belts = pd.read_csv(catalog / "min_share_0" / "segment_belt.csv")
    partner_of = {**PARTNER, **{pm: ph for ph, pm in PARTNER.items()}}
    per_run, fates, steps, cluster_rows, openings = [], [], [], [], {}
    with RunContext.from_namespace(args, name="pole_h_contrasts"):
        for cube in CUBES:
            runs = AC.load_runs(Path(args.output_root), cube)
            cp_dir = endpoint_changepoints_dir(Path(args.output_root), cube, own_elbow=True)
            order, _ = signatures.panel_b_table(clusters, symmetry, belts, cube)
            ticks = {int(r.cluster_label): str(r.tick).replace("\n", " ") for r in order.itertuples(index=False)}
            k_sel = int(selected[cube])
            painted_sel = {}
            for k in sorted({k_sel, int(selected[partner_of[cube]])}):
                rows, painted = cluster_state_rows(AC, cube, k, k_sel, runs, _segments(cp_dir, k), ticks)
                cluster_rows.extend(rows)
                if k == k_sel:
                    painted_sel = painted
            for tid, run in runs.items():
                rec, fate_rows, step_rows, done = run_record(AC, cube, tid, run, painted_sel[tid])
                per_run.append(rec)
                fates.extend(fate_rows)
                steps.extend(step_rows)
                openings[(cube, tid)] = done
            print(f"{cube}: {len(runs)} runs, k = {k_sel}", flush=True)

        per_run_df = pd.DataFrame(per_run)
        whole = whole_pole_table(per_run_df, Path(args.replica_outliers), args.whole_pole_share)
        dropped = {ph: set(whole.loc[(whole["cohort"] == ph) & whole["loosened"], "traj_id"]) for ph in PARTNER}
        rng = np.random.default_rng(args.seed)
        contrasts = pd.DataFrame(contrast_rows(per_run_df, openings, dropped, args.n_boot, rng))

        per_run_df.to_csv(out_dir / "per_run.csv", index=False)
        contact_state_table(per_run_df).to_csv(out_dir / "contact_states.csv", index=False)
        contrasts.to_csv(out_dir / "contrasts.csv", index=False)
        pd.DataFrame(fates).to_csv(out_dir / "first_donor_fates.csv", index=False)
        pd.DataFrame(steps).to_csv(out_dir / "edge_steps.csv", index=False)
        pd.DataFrame(cluster_rows).to_csv(out_dir / "cluster_states.csv", index=False)
        whole.to_csv(out_dir / "whole_pole_runs.csv", index=False)
        listed = {cube: sorted(runs) for cube, runs in dropped.items()}
        print(f"loosened runs dropped in the second pass: {listed}")
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
