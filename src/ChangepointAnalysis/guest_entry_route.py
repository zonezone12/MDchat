"""Map iodide entry routes from stored sustained-entry timings.

Uses ``output/guest_event_cotiming/guest_dwells.csv`` (or an equivalent table)
so only trajectories with a debounced entry are opened, and only a short
frame window around each entry is analysed.

Route labels
------------
At the crossing frame (and over the approach window), the entering iodide is
assigned to:

* the monomer face whose outward COM vector best aligns with the
  iodide–assembly-centre vector (``M0``…``M5``);
* the closest cage heavy atom, labelled ``M{k}:{name}(id=N)``.

Both use the same approach-majority rule (outside the cavity, lag < 0), with
the crossing-frame value as fallback. Distances to every R1 endpoint site are
recorded in the same window so pole-H vs pole-M contact can be compared
without a full-trajectory pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .gsa_cohort_run import KNOWN_CUBES
from .pipeline import _load_universe
from .traj_paths import expand_trajectories, unique_trajectory_ids

CAVITY_RADIUS = 8.0
DEFAULT_PRE_PS = 200
DEFAULT_POST_PS = 100
DEFAULT_MIN_DWELL = 20
R1_ROLE_PREFIX = "R1"


@dataclass(frozen=True)
class EntryWindow:
    cube: str
    traj_id: str
    entry_frame: int
    length: int
    censored: bool
    pre: int
    post: int

    @property
    def start(self) -> int:
        return max(0, int(self.entry_frame) - int(self.pre))

    @property
    def stop(self) -> int:
        return int(self.entry_frame) + int(self.post) + 1


def load_entry_events(
    dwells: Path | str,
    *,
    cubes: Optional[Sequence[str]] = None,
    min_dwell: int = DEFAULT_MIN_DWELL,
) -> pd.DataFrame:
    """Sustained iodide entries from ``guest_dwells.csv``."""
    df = pd.read_csv(dwells)
    need = {"cube", "traj_id", "event", "start", "length", "censored", "min_dwell"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{dwells} missing columns: {sorted(missing)}")
    out = df[(df["event"] == "entry") & (df["min_dwell"].astype(int) == int(min_dwell))].copy()
    if cubes is not None:
        wanted = set(cubes)
        out = out[out["cube"].isin(wanted)]
    out["start"] = out["start"].astype(int)
    out["length"] = out["length"].astype(int)
    out["censored"] = out["censored"].astype(bool)
    return out.reset_index(drop=True)


def plan_entry_windows(
    entries: pd.DataFrame,
    *,
    pre: int = DEFAULT_PRE_PS,
    post: int = DEFAULT_POST_PS,
) -> list[EntryWindow]:
    """One window per sustained entry."""
    windows: list[EntryWindow] = []
    for rec in entries.itertuples(index=False):
        windows.append(
            EntryWindow(
                cube=str(rec.cube),
                traj_id=str(rec.traj_id),
                entry_frame=int(rec.start),
                length=int(rec.length),
                censored=bool(rec.censored),
                pre=int(pre),
                post=int(post),
            )
        )
    return windows


def index_trajectories(
    traj_paths: Sequence[Path | str],
    *,
    cube: Optional[str] = None,
) -> dict[str, Path]:
    """Map ``traj_id`` → path using the same id rules as the feature pipeline.

    Feature / dwell tables store ids with the cube prefix stripped
    (``109345_mdcrd_v``). Local flat files are often named
    ``{CUBE}_109345_mdcrd_v.trj``, so both forms are registered when *cube*
    is given.
    """
    paths = [Path(p) for p in traj_paths]
    ids = unique_trajectory_ids(paths)
    out: dict[str, Path] = {}
    prefix = f"{cube}_" if cube else ""
    for tid, path in zip(ids, paths):
        out[tid] = path
        if prefix and tid.startswith(prefix):
            out[tid[len(prefix) :]] = path
    return out


def _parse_atom_ids(text: Any) -> list[int]:
    if text is None or (isinstance(text, float) and not np.isfinite(text)):
        return []
    return [int(float(tok)) for tok in str(text).replace("|", " ").replace(",", " ").split() if tok]


def r1_atom_ids_by_monomer(roles: pd.DataFrame, cube: str) -> dict[int, list[int]]:
    """MDA atom *ids* of R1 sites per monomer from ``site_roles.csv``."""
    sub = roles[roles["cohort"].astype(str) == str(cube)]
    if sub.empty:
        raise ValueError(f"No site_roles rows for cube {cube}")
    out: dict[int, list[int]] = {}
    for rec in sub.itertuples(index=False):
        role = str(rec.role)
        if not role.startswith(R1_ROLE_PREFIX):
            continue
        mon = int(rec.monomer)
        out.setdefault(mon, [])
        out[mon].extend(_parse_atom_ids(rec.atom_ids))
    if not out:
        raise ValueError(f"No R1 roles found for cube {cube}")
    return {m: sorted(set(ids)) for m, ids in out.items()}


def _safe_unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros_like(v)
    return v / n


def face_alignment_scores(
    guest_pos: np.ndarray,
    assembly_com: np.ndarray,
    monomer_coms: np.ndarray,
) -> np.ndarray:
    """Cosine of guest direction vs each monomer outward COM vector."""
    g = np.asarray(guest_pos, dtype=float) - np.asarray(assembly_com, dtype=float)
    g_hat = _safe_unit(g)
    scores = np.empty(len(monomer_coms), dtype=float)
    for i, com in enumerate(monomer_coms):
        scores[i] = float(np.dot(g_hat, _safe_unit(np.asarray(com, dtype=float) - assembly_com)))
    return scores


def assign_face(scores: np.ndarray) -> int:
    return int(np.argmax(scores))


def atom_route_label(monomer: int, name: str, atom_id: int) -> str:
    """Stable closest-atom label, e.g. ``M2:C62(id=72)``."""
    return f"M{int(monomer)}:{name}(id={int(atom_id)})"


def majority_label(labels: Sequence[str]) -> Optional[str]:
    """Most frequent label; ties keep the first-seen winner."""
    if not labels:
        return None
    vals, counts = np.unique(np.asarray(labels, dtype=object), return_counts=True)
    return str(vals[int(np.argmax(counts))])


def _entering_iodide_index(
    guest_pos: np.ndarray,
    center: np.ndarray,
    *,
    prev_pos: Optional[np.ndarray] = None,
) -> int:
    """Index of the iodide that defines the cavity crossing."""
    d = np.linalg.norm(guest_pos - center[None, :], axis=1)
    inside = np.flatnonzero(d <= CAVITY_RADIUS)
    if inside.size == 1:
        return int(inside[0])
    if inside.size > 1 and prev_pos is not None and len(prev_pos) == len(guest_pos):
        d_prev = np.linalg.norm(prev_pos - center[None, :], axis=1)
        crossed = [i for i in inside if d_prev[i] > CAVITY_RADIUS]
        if crossed:
            return int(min(crossed, key=lambda i: d[i]))
    return int(np.argmin(d))


def analyse_trajectory_entries(
    *,
    topology: Path | str,
    traj_path: Path | str,
    traj_id: str,
    cube: str,
    windows: Sequence[EntryWindow],
    monomer_selections: Sequence[str],
    guest_sel: str,
    r1_ids: dict[int, list[int]],
    traj_format: Optional[str] = None,
    cavity_radius: float = CAVITY_RADIUS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read only the union of entry windows; return per-frame and per-entry tables."""
    if not windows:
        empty = pd.DataFrame()
        return empty, empty

    u = _load_universe(topology, traj_path, traj_format=traj_format)
    n_frames = len(u.trajectory)
    mon_ag = [u.select_atoms(sel) for sel in monomer_selections]
    guest_ag = u.select_atoms(guest_sel)
    if len(guest_ag) == 0:
        raise ValueError(f"{traj_id}: guest selection {guest_sel!r} matched no atoms")
    if any(len(ag) == 0 for ag in mon_ag):
        raise ValueError(f"{traj_id}: empty monomer selection")

    r1_flat = sorted({i for ids in r1_ids.values() for i in ids})
    id_to_mon = {aid: m for m, ids in r1_ids.items() for aid in ids}
    # Heavy atoms only (Amber tip/H names are not always ``H*``).
    # Filter by mass in Python: MDA selection strings do not accept ``mass >``.
    gsa_res = str(mon_ag[0].resnames[0])
    cage = u.select_atoms(f"resname {gsa_res}")
    cage = cage[cage.masses > 2.0]
    if len(cage) == 0:
        cage = u.select_atoms(f"resname {gsa_res} and not name H*")
    atom_to_monomer: dict[int, int] = {}
    for mi, ag in enumerate(mon_ag):
        for aid in ag.ids:
            atom_to_monomer[int(aid)] = mi
    r1_ag = (
        u.select_atoms(f"id {' '.join(str(i) for i in r1_flat)}")
        if r1_flat
        else u.select_atoms("index -1")
    )
    r1_order = np.argsort(r1_ag.ids) if len(r1_ag) else np.array([], dtype=int)
    frame_rows: list[dict] = []
    summary_rows: list[dict] = []

    # One sequential pass over the union of windows. Amber TRJ still seeks from
    # the file start once per trajectory, but metrics are only computed on this
    # span and only for trajs that have a sustained entry.
    f0 = min(w.start for w in windows)
    f1 = min(n_frames, max(w.stop for w in windows))

    cache: dict[int, dict[str, Any]] = {}
    prev_guest: Optional[np.ndarray] = None
    for ts in u.trajectory[f0:f1]:
        frame = int(ts.frame)
        mon_coms = np.vstack([ag.center_of_mass() for ag in mon_ag])
        center = mon_coms.mean(axis=0)
        guest_pos = np.asarray(guest_ag.positions, dtype=float)
        gi = _entering_iodide_index(guest_pos, center, prev_pos=prev_guest)
        g = guest_pos[gi]
        radial = float(np.linalg.norm(g - center))
        scores = face_alignment_scores(g, center, mon_coms)
        face = assign_face(scores)
        d_cage = np.linalg.norm(cage.positions - g[None, :], axis=1)
        nearest_i = int(np.argmin(d_cage))
        nearest_atom = cage[nearest_i]
        nearest_id = int(nearest_atom.id)
        nearest_mon = int(atom_to_monomer.get(nearest_id, -1))
        nearest_name = str(nearest_atom.name)
        nearest_label = atom_route_label(nearest_mon, nearest_name, nearest_id)
        if len(r1_ag):
            r1_pos = np.asarray(r1_ag.positions[r1_order], dtype=float)
            d_r1 = np.linalg.norm(r1_pos - g[None, :], axis=1)
            r1_min = float(d_r1.min())
            nearest_r1_id = int(r1_ag.ids[r1_order][int(np.argmin(d_r1))])
            r1_mon = int(id_to_mon.get(nearest_r1_id, -1))
        else:
            r1_min = float("nan")
            nearest_r1_id = -1
            r1_mon = -1
        cache[frame] = {
            "radial": radial,
            "face": face,
            "scores": scores,
            "guest_index": gi,
            "guest_pos": g.copy(),
            "center": center.copy(),
            "mon_coms": mon_coms.copy(),
            "nearest_atom_id": nearest_id,
            "nearest_atom_name": nearest_name,
            "nearest_atom_monomer": nearest_mon,
            "nearest_atom_label": nearest_label,
            "nearest_resname": str(nearest_atom.resname),
            "guest_cage_min": float(d_cage[nearest_i]),
            "r1_min": r1_min,
            "nearest_r1_id": nearest_r1_id,
            "nearest_r1_monomer": r1_mon,
        }
        prev_guest = guest_pos

    for w in windows:
        approach_faces: list[int] = []
        approach_atoms: list[str] = []
        approach_r1: list[float] = []
        crossing = cache.get(int(w.entry_frame))
        if crossing is None and int(w.entry_frame) >= n_frames:
            continue
        # If entry frame fell outside the sliced range somehow, skip.
        if crossing is None:
            # fall back to nearest cached frame at/after entry
            later = [f for f in cache if f >= w.entry_frame]
            if not later:
                continue
            crossing = cache[min(later)]
            entry_frame_used = min(later)
        else:
            entry_frame_used = int(w.entry_frame)

        for frame in range(w.start, min(w.stop, n_frames)):
            snap = cache.get(frame)
            if snap is None:
                continue
            lag = frame - int(w.entry_frame)
            row = {
                "cube": cube,
                "traj_id": traj_id,
                "entry_frame": int(w.entry_frame),
                "frame": frame,
                "lag_ps": lag,
                "guest_index": snap["guest_index"],
                "radial_distance": snap["radial"],
                "inside_cavity": snap["radial"] <= cavity_radius,
                "face": snap["face"],
                "face_label": f"M{snap['face']}",
                "guest_cage_min": snap["guest_cage_min"],
                "nearest_atom_id": snap["nearest_atom_id"],
                "nearest_atom_name": snap["nearest_atom_name"],
                "nearest_atom_monomer": snap["nearest_atom_monomer"],
                "nearest_atom_label": snap["nearest_atom_label"],
                "r1_min_distance": snap["r1_min"],
                "nearest_r1_id": snap["nearest_r1_id"],
                "nearest_r1_monomer": snap["nearest_r1_monomer"],
            }
            for i, s in enumerate(snap["scores"]):
                row[f"face_score_M{i}"] = float(s)
            frame_rows.append(row)
            if lag < 0 and snap["radial"] > cavity_radius:
                approach_faces.append(int(snap["face"]))
                approach_atoms.append(str(snap["nearest_atom_label"]))
                if np.isfinite(snap["r1_min"]):
                    approach_r1.append(float(snap["r1_min"]))

        # Majority face / atom on the outside approach; fall back to crossing.
        if approach_faces:
            vals, counts = np.unique(approach_faces, return_counts=True)
            route_face = int(vals[int(np.argmax(counts))])
            route_source = "approach_majority"
        else:
            route_face = int(crossing["face"])
            route_source = "crossing_face"
        route_atom = majority_label(approach_atoms) or str(crossing["nearest_atom_label"])
        route_atom_source = "approach_majority" if approach_atoms else "crossing_atom"

        summary_rows.append(
            {
                "cube": cube,
                "traj_id": traj_id,
                "entry_frame": int(w.entry_frame),
                "entry_frame_used": entry_frame_used,
                "dwell_length_ps": int(w.length),
                "censored": bool(w.censored),
                "pre_ps": int(w.pre),
                "post_ps": int(w.post),
                "route_face": route_face,
                "route_face_label": f"M{route_face}",
                "route_source": route_source,
                "route_atom_label": route_atom,
                "route_atom_source": route_atom_source,
                "crossing_face": int(crossing["face"]),
                "crossing_radial": float(crossing["radial"]),
                "crossing_guest_cage_min": float(crossing["guest_cage_min"]),
                "crossing_r1_min": float(crossing["r1_min"]),
                "crossing_nearest_r1_monomer": int(crossing["nearest_r1_monomer"]),
                "crossing_nearest_atom_id": int(crossing["nearest_atom_id"]),
                "crossing_nearest_atom_name": str(crossing["nearest_atom_name"]),
                "crossing_nearest_atom_monomer": int(crossing["nearest_atom_monomer"]),
                "crossing_nearest_atom_label": str(crossing["nearest_atom_label"]),
                "approach_r1_min": float(np.min(approach_r1)) if approach_r1 else float("nan"),
                "approach_r1_median": float(np.median(approach_r1)) if approach_r1 else float("nan"),
                "n_approach_frames": int(len(approach_faces)),
            }
        )

    return pd.DataFrame(frame_rows), pd.DataFrame(summary_rows)


def summarise_routes(summary: pd.DataFrame) -> pd.DataFrame:
    """Per-cube route and R1 proximity tallies."""
    if summary.empty:
        return pd.DataFrame()
    rows = []
    for cube, part in summary.groupby("cube"):
        face_counts = part["route_face_label"].value_counts()
        atom_col = "route_atom_label" if "route_atom_label" in part.columns else None
        atom_counts = part[atom_col].value_counts() if atom_col else pd.Series(dtype=int)
        rows.append(
            {
                "cube": cube,
                "n_entries": len(part),
                "n_traj": int(part["traj_id"].nunique()),
                "median_crossing_radial": float(part["crossing_radial"].median()),
                "median_crossing_r1_min": float(part["crossing_r1_min"].median()),
                "median_approach_r1_min": float(part["approach_r1_min"].median()),
                "top_route_face": str(face_counts.index[0]) if len(face_counts) else "",
                "top_route_share": float(face_counts.iloc[0] / len(part)) if len(face_counts) else float("nan"),
                "top_route_atom": str(atom_counts.index[0]) if len(atom_counts) else "",
                "top_route_atom_share": (
                    float(atom_counts.iloc[0] / len(part)) if len(atom_counts) else float("nan")
                ),
                "n_unique_route_atoms": int(atom_counts.size),
                **{f"n_{lab}": int(face_counts.get(lab, 0)) for lab in (f"M{i}" for i in range(6))},
            }
        )
    return pd.DataFrame(rows)


def map_iodide_entry_routes(
    *,
    cube: str,
    topology: Path | str,
    trajectories: Sequence[str] | Sequence[Path],
    dwells: Path | str = "output/guest_event_cotiming/guest_dwells.csv",
    site_roles: Path | str = "output/atomic_contacts/site_roles.csv",
    out_dir: Path | str = "output/iodide_entry_routes",
    min_dwell: int = DEFAULT_MIN_DWELL,
    pre_ps: int = DEFAULT_PRE_PS,
    post_ps: int = DEFAULT_POST_PS,
    guest_selection: str = "resname IOD",
    gsa_resname: str = "MOL",
    n_monomers: int = 6,
    traj_format: Optional[str] = None,
    list_only: bool = False,
) -> dict[str, Path]:
    """Map entry routes for one cube; write CSVs under *out_dir*."""
    from src.utils.gsa_selections import resolve_selections

    cube = str(cube)
    if cube not in KNOWN_CUBES:
        raise ValueError(f"Unknown cube {cube!r}; expected one of {KNOWN_CUBES}")

    entries = load_entry_events(dwells, cubes=[cube], min_dwell=min_dwell)
    windows = plan_entry_windows(entries, pre=pre_ps, post=post_ps)
    traj_index = index_trajectories(
        expand_trajectories([str(p) for p in trajectories]),
        cube=cube,
    )

    wanted_ids = sorted({w.traj_id for w in windows})
    available = {tid: traj_index[tid] for tid in wanted_ids if tid in traj_index}
    missing = [tid for tid in wanted_ids if tid not in traj_index]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = pd.DataFrame(
        [
            {
                "cube": cube,
                "traj_id": tid,
                "n_entries": int(sum(1 for w in windows if w.traj_id == tid)),
                "status": "available" if tid in available else "missing_trajectory",
                "traj_path": str(available[tid]) if tid in available else "",
            }
            for tid in wanted_ids
        ]
    )
    plan_path = out_dir / f"{cube}_entry_route_plan.csv"
    plan.to_csv(plan_path, index=False)

    if list_only:
        return {"plan": plan_path}

    if not available:
        raise FileNotFoundError(
            f"No trajectories on disk for {cube} entries. "
            f"{len(wanted_ids)} trajs have entries; 0 resolved. See {plan_path}"
        )

    roles = pd.read_csv(site_roles)
    r1_ids = r1_atom_ids_by_monomer(roles, cube)

    # Resolve monomer selections once from topology (coords optional).
    u0 = _load_universe(topology, next(iter(available.values())), traj_format=traj_format)
    sels = resolve_selections(u0, gsa_resname=gsa_resname, n_monomers=n_monomers, auto_tooth=False)
    del u0

    frame_parts: list[pd.DataFrame] = []
    summary_parts: list[pd.DataFrame] = []
    for tid, path in sorted(available.items()):
        tw = [w for w in windows if w.traj_id == tid]
        print(f"{cube} {tid}: {len(tw)} entr{'y' if len(tw) == 1 else 'ies'} → {path}", flush=True)
        frames, summary = analyse_trajectory_entries(
            topology=topology,
            traj_path=path,
            traj_id=tid,
            cube=cube,
            windows=tw,
            monomer_selections=sels.monomer_selections,
            guest_sel=guest_selection,
            r1_ids=r1_ids,
            traj_format=traj_format,
        )
        if not frames.empty:
            frame_parts.append(frames)
        if not summary.empty:
            summary_parts.append(summary)

    frames_df = pd.concat(frame_parts, ignore_index=True) if frame_parts else pd.DataFrame()
    summary_df = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    cube_summary = summarise_routes(summary_df)

    written = {
        "plan": plan_path,
        "frames": out_dir / f"{cube}_entry_route_frames.csv",
        "entries": out_dir / f"{cube}_entry_routes.csv",
        "summary": out_dir / f"{cube}_entry_route_summary.csv",
    }
    frames_df.to_csv(written["frames"], index=False)
    summary_df.to_csv(written["entries"], index=False)
    cube_summary.to_csv(written["summary"], index=False)

    skip_path = out_dir / f"{cube}_entry_route_missing.txt"
    skip_path.write_text(
        "\n".join(missing) + ("\n" if missing else ""),
        encoding="utf-8",
    )
    written["missing"] = skip_path
    print(
        f"{cube}: mapped {len(summary_df)} entries from {len(available)} trajs; "
        f"missing {len(missing)} trajs with entries",
        flush=True,
    )
    return written


def merge_cube_summaries(
    out_dir: Path | str,
    cubes: Sequence[str] = KNOWN_CUBES,
) -> Path:
    """Concatenate per-cube summary CSVs into one cohort table."""
    out_dir = Path(out_dir)
    parts = []
    for cube in cubes:
        path = out_dir / f"{cube}_entry_route_summary.csv"
        if path.is_file():
            parts.append(pd.read_csv(path))
    if not parts:
        raise FileNotFoundError(f"No per-cube summaries under {out_dir}")
    dest = out_dir / "all_cubes_entry_route_summary.csv"
    pd.concat(parts, ignore_index=True).to_csv(dest, index=False)
    return dest
