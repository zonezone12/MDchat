"""Map iodide entry routes using stored sustained-entry timings.

Only trajectories that appear as ``event=entry`` in ``guest_dwells.csv`` are
opened, and only a ±window around each entry is analysed.

Examples
--------
Topology name sets the cube (``BHHpH_ca.prmtop`` → BHHpH); ``--cube`` is optional::

    python scripts/map_iodide_entry_routes.py `
        --topology traj/BHHpH_ca.prmtop `
        --trajectories "$TRAJ_DIR/*/mdcrd_v"

Plan which trajs are needed (no coordinate read)::

    python scripts/map_iodide_entry_routes.py --topology traj/BHHpH_ca.prmtop --list-only

All six cubes when topologies live in ``--traj-dir``::

    python scripts/map_iodide_entry_routes.py --all-cubes --traj-dir traj
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ChangepointAnalysis.gsa_cohort_run import KNOWN_CUBES
from src.ChangepointAnalysis.guest_entry_route import (
    DEFAULT_MIN_DWELL,
    DEFAULT_POST_PS,
    DEFAULT_PRE_PS,
    map_iodide_entry_routes,
    merge_cube_summaries,
)
from src.ChangepointAnalysis.metastable_pipeline import _cube_from_topology
from src.ChangepointAnalysis.traj_paths import format_no_trajectories_error


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--cube",
        choices=list(KNOWN_CUBES),
        default=None,
        help="GSA cube; inferred from --topology (e.g. BHHpH_ca.prmtop) if omitted",
    )
    p.add_argument(
        "--all-cubes",
        action="store_true",
        help="Run every cube under --traj-dir with the traj glob template",
    )
    p.add_argument(
        "--topology",
        type=Path,
        default=None,
        help="Shared topology; cube is taken from the filename when --cube is omitted",
    )
    p.add_argument(
        "--trajectories",
        nargs="+",
        default=None,
        help="Trajectory paths or globs (only entry trajs are opened)",
    )
    p.add_argument(
        "--traj-dir",
        type=Path,
        default=ROOT / "traj",
        help="Directory with {CUBE}_ca.prmtop (and optional local trajs)",
    )
    p.add_argument(
        "--traj-glob-template",
        default="{traj_dir}/{cube}_*_mdcrd_v.trj",
        help="Used with --all-cubes / when --trajectories is omitted",
    )
    p.add_argument(
        "--dwells",
        type=Path,
        default=ROOT / "output" / "guest_event_cotiming" / "guest_dwells.csv",
    )
    p.add_argument(
        "--site-roles",
        type=Path,
        default=ROOT / "output" / "atomic_contacts" / "site_roles.csv",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "output" / "iodide_entry_routes",
    )
    p.add_argument("--min-dwell", type=int, default=DEFAULT_MIN_DWELL)
    p.add_argument("--pre-ps", type=int, default=DEFAULT_PRE_PS)
    p.add_argument("--post-ps", type=int, default=DEFAULT_POST_PS)
    p.add_argument("--guest-selection", default="resname IOD")
    p.add_argument("--gsa-resname", default="MOL")
    p.add_argument("--n-monomers", type=int, default=6)
    p.add_argument("--traj-format", default=None)
    p.add_argument(
        "--list-only",
        action="store_true",
        help="Write the entry-traj plan CSV without reading coordinates",
    )
    return p.parse_args()


def _resolve_cube(args: argparse.Namespace) -> str:
    if args.cube:
        cube = args.cube
    elif args.topology is not None:
        cube = _cube_from_topology(args.topology)
    else:
        raise SystemExit("Provide --topology (cube inferred) or --cube, or use --all-cubes")
    if cube not in KNOWN_CUBES:
        raise SystemExit(f"Unknown cube {cube!r} from topology/flag; expected one of {KNOWN_CUBES}")
    if args.cube and args.topology is not None:
        inferred = _cube_from_topology(args.topology)
        if inferred in KNOWN_CUBES and inferred != args.cube:
            raise SystemExit(
                f"--cube {args.cube} does not match topology {args.topology.name} ({inferred})"
            )
    return cube


def _jobs(args: argparse.Namespace) -> list[tuple[str, Path, list[str]]]:
    if args.all_cubes:
        jobs = []
        for cube in KNOWN_CUBES:
            topo = args.traj_dir / f"{cube}_ca.prmtop"
            glob_pat = args.traj_glob_template.format(traj_dir=args.traj_dir, cube=cube)
            jobs.append((cube, topo, [glob_pat]))
        return jobs
    cube = _resolve_cube(args)
    topo = args.topology or (args.traj_dir / f"{cube}_ca.prmtop")
    if args.trajectories:
        trajs = list(args.trajectories)
    else:
        trajs = [args.traj_glob_template.format(traj_dir=args.traj_dir, cube=cube)]
    return [(cube, Path(topo), trajs)]


def main() -> int:
    args = parse_args()
    try:
        jobs = _jobs(args)
    except SystemExit as exc:
        print(exc, flush=True)
        return 2

    any_ok = False
    for cube, topo, trajs in jobs:
        if not topo.is_file():
            print(f"skip {cube}: missing topology {topo}", flush=True)
            continue
        try:
            written = map_iodide_entry_routes(
                cube=cube,
                topology=topo,
                trajectories=trajs,
                dwells=args.dwells,
                site_roles=args.site_roles,
                out_dir=args.out_dir,
                min_dwell=args.min_dwell,
                pre_ps=args.pre_ps,
                post_ps=args.post_ps,
                guest_selection=args.guest_selection,
                gsa_resname=args.gsa_resname,
                n_monomers=args.n_monomers,
                traj_format=args.traj_format,
                list_only=args.list_only,
            )
        except FileNotFoundError as exc:
            msg = str(exc)
            if "No trajectories" in msg or "No guest" in msg:
                print(msg, flush=True)
                print(format_no_trajectories_error(trajs), flush=True)
                continue
            raise
        any_ok = True
        for key, path in written.items():
            print(f"wrote {key}: {path}", flush=True)

    if args.all_cubes and not args.list_only:
        try:
            merged = merge_cube_summaries(args.out_dir)
            print(f"wrote merged: {merged}", flush=True)
            any_ok = True
        except FileNotFoundError as exc:
            print(exc, flush=True)

    return 0 if any_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
