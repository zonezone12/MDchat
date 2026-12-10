"""Window planning and geometric face assignment for iodide entry routes."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.ChangepointAnalysis.guest_entry_route import (
    assign_face,
    atom_route_label,
    face_alignment_scores,
    index_trajectories,
    load_entry_events,
    majority_label,
    plan_entry_windows,
    r1_atom_ids_by_monomer,
    summarise_routes,
)


def test_index_trajectories_strips_cube_prefix(tmp_path: Path):
    path = tmp_path / "BHHpM_109345_mdcrd_v.trj"
    path.write_text("x", encoding="utf-8")
    idx = index_trajectories([path], cube="BHHpM")
    assert idx["BHHpM_109345_mdcrd_v"] == path
    assert idx["109345_mdcrd_v"] == path


def test_face_assignment_picks_aligned_monomer():
    center = np.zeros(3)
    # Six axis-aligned face centres of a cube.
    coms = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    guest = np.array([2.5, 0.1, -0.05])
    scores = face_alignment_scores(guest, center, coms)
    assert assign_face(scores) == 0
    guest2 = np.array([-0.2, 0.0, -3.0])
    assert assign_face(face_alignment_scores(guest2, center, coms)) == 5


def test_atom_route_label_and_majority():
    assert atom_route_label(2, "C62", 72) == "M2:C62(id=72)"
    assert majority_label(["M0:C1(id=1)", "M2:C62(id=72)", "M2:C62(id=72)"]) == "M2:C62(id=72)"
    assert majority_label([]) is None


def test_load_entry_events_filters_min_dwell(tmp_path: Path):
    rows = [
        dict(state=True, start=100, length=50, event="entry", censored=False, cube="BHHpH", traj_id="a", min_dwell=20),
        dict(state=True, start=200, length=50, event="entry", censored=False, cube="BHHpH", traj_id="a", min_dwell=10),
        dict(state=False, start=0, length=100, event="start", censored=False, cube="BHHpH", traj_id="a", min_dwell=20),
        dict(state=True, start=50, length=40, event="entry", censored=True, cube="BMMpM", traj_id="b", min_dwell=20),
    ]
    path = tmp_path / "dwells.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    got = load_entry_events(path, cubes=["BHHpH"], min_dwell=20)
    assert len(got) == 1 and int(got.iloc[0]["start"]) == 100
    windows = plan_entry_windows(got, pre=20, post=10)
    assert windows[0].start == 80 and windows[0].stop == 111


def test_r1_atom_ids_and_summary():
    roles = pd.DataFrame(
        [
            {"cohort": "BHHpH", "monomer": 0, "site_index": 3, "kind": "ring", "role": "R1 aryl ring", "atom_ids": "10 11"},
            {"cohort": "BHHpH", "monomer": 1, "site_index": 3, "kind": "ring", "role": "R1 aryl ring", "atom_ids": "20"},
            {"cohort": "BHHpH", "monomer": 0, "site_index": 0, "kind": "ring", "role": "Ph ring", "atom_ids": "1 2"},
        ]
    )
    ids = r1_atom_ids_by_monomer(roles, "BHHpH")
    assert ids[0] == [10, 11] and ids[1] == [20]

    summary = pd.DataFrame(
        [
            {
                "cube": "BHHpH",
                "traj_id": "a",
                "route_face_label": "M0",
                "route_atom_label": "M0:C10(id=10)",
                "crossing_radial": 7.5,
                "crossing_r1_min": 4.0,
                "approach_r1_min": 5.0,
            },
            {
                "cube": "BHHpH",
                "traj_id": "b",
                "route_face_label": "M0",
                "route_atom_label": "M0:C10(id=10)",
                "crossing_radial": 7.6,
                "crossing_r1_min": 4.2,
                "approach_r1_min": 5.5,
            },
            {
                "cube": "BHHpH",
                "traj_id": "c",
                "route_face_label": "M2",
                "route_atom_label": "M2:C62(id=72)",
                "crossing_radial": 7.7,
                "crossing_r1_min": 6.0,
                "approach_r1_min": 6.1,
            },
        ]
    )
    tallies = summarise_routes(summary)
    assert len(tallies) == 1
    assert tallies.iloc[0]["top_route_face"] == "M0"
    assert tallies.iloc[0]["top_route_atom"] == "M0:C10(id=10)"
    assert tallies.iloc[0]["n_M0"] == 2 and tallies.iloc[0]["n_M2"] == 1
