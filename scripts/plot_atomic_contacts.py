#!/usr/bin/env python3
"""Figures for ``scripts/atomic_contacts.py``.

- ``docs/figures/atomic_metastructures.png``: Murata's Figure (c) drawn from
  the data. Each panel is one Murata class of one cube, relabelled so that
  the broken edge (or the open R3-end donor, in B) sits in the middle. The
  belt is unrolled: pole-1 monomers on top, pole-2 monomers below, belt
  edges as the zigzag between them. Arcs above and below are the pole
  cation–π contacts (arrow from the Py⁺ donor to the Ph acceptor); the dot
  on each belt edge is the equatorial cation–π across it. Colour is the
  share of the class's apo frames in which the contact is open (d1: long).
- ``docs/figures/atomic_edge_order.png``: when the two edge donors open and
  close relative to the d1 switch of their edge.
- ``docs/figures/atomic_cluster_contacts.png``: open share of every contact
  per selected-k cluster, in the cluster's own monomer labels.

Example
-------
python scripts/plot_atomic_contacts.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ChangepointAnalysis import atomic_contacts as ac
from src.utils.run_log import RunContext

SERIES = ("BMMpM", "BMHpM", "BHHpM", "BMMpH", "BMHpH", "BHHpH")
MURATA_NAME = {"BMMpM": "1₆", "BMHpM": "2₆", "BHHpM": "3₆"}
CLASSES = ("A", "B", "C1", "C2", "other")
POLE1 = "#2166ac"
POLE2 = "#e08214"
INK = "0.15"
OPEN_CMAP = LinearSegmentedColormap.from_list("open", ["#d9d9d9", "#fdae61", "#d7191c"])
LONG_CMAP = LinearSegmentedColormap.from_list("long", ["#bdbdbd", "#9e9ac8", "#54278f"])
NORM = Normalize(0.0, 100.0)

# Unrolled belt around E0: x position and row (1 = pole 1 on top, 0 = pole 2 below).
SPOT = {1: (-2.0, 1.0), 5: (-1.0, 0.0), 0: (0.0, 1.0), 4: (1.0, 0.0), 2: (2.0, 1.0), 3: (3.0, 0.0)}
GHOST = {(3, 1): ((3.0, 0.0), (4.0, 1.0))}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot atom-level metastructures.")
    p.add_argument("--in-dir", type=Path, default=ROOT / "output" / "atomic_contacts")
    p.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "figures")
    p.add_argument(
        "--catalog-dir",
        type=Path,
        default=ROOT / "output" / "metastable_structures_physical_k",
    )
    return p.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.linewidth": 0.6,
            "savefig.dpi": 300,
        }
    )


def _signatures():
    path = ROOT / "scripts" / "plot_contact_signatures.py"
    spec = importlib.util.spec_from_file_location("plot_contact_signatures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cube_title(cube: str) -> str:
    name = MURATA_NAME.get(cube)
    return f"{cube} ({name})" if name else f"{cube} (unpublished)"


def _edge_points(i: int, j: int) -> tuple[tuple[float, float], tuple[float, float]]:
    if (i, j) in GHOST:
        return GHOST[(i, j)]
    return SPOT[i], SPOT[j]


LABEL_MIN_PCT = 15.0


def _pct_text(ax, xy, pct: float, color: str = INK) -> None:
    if pct >= LABEL_MIN_PCT:
        ax.text(
            xy[0], xy[1], f"{pct:.0f}", ha="center", va="center", fontsize=5.4, color=color, zorder=6,
            bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.8},
        )


def draw_motif(ax, values: dict[str, np.ndarray]) -> None:
    """One unrolled-belt diagram from canonical open shares (0–100) per kind.

    Monomer 0 (top, centre) is the R2 end and monomer 4 (bottom, centre) the
    R3 end of the edge at the centre; both are outlined in black.
    """
    ax.set_xlim(-2.8, 4.4)
    ax.set_ylim(-0.95, 1.95)
    ax.set_aspect("equal")
    ax.axis("off")
    for k, (i, j) in enumerate(ac.D1_PAIRS):
        a, b = _edge_points(i, j)
        pct = float(values["d1"][k])
        width = 1.4 + 3.4 * pct / 100.0
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LONG_CMAP(NORM(pct)), lw=width, zorder=1, solid_capstyle="round")
        if (i, j) in GHOST:
            ax.plot([-2.0, -2.5], [1.0, 0.5], color=LONG_CMAP(NORM(pct)), lw=width, zorder=1, ls=(0, (1.5, 1.0)))
        qpct = float(values["eq"][ac.EQ_EDGE.index(k)])
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        ax.add_patch(Circle(mid, 0.15, facecolor=OPEN_CMAP(NORM(qpct)), edgecolor=INK, lw=0.4, zorder=3))
        _pct_text(ax, (mid[0] + 0.33, mid[1]), qpct, color="#b2182b")
        _pct_text(ax, (mid[0] - 0.33, mid[1]), pct, color="#54278f")
    for k, (a, b) in enumerate(ac.POLE_PAIRS):
        pa, pb = SPOT[a], SPOT[b]
        top = pa[1] > 0.5
        lift = 0.13 if top else -0.13
        span = abs(pb[0] - pa[0])
        bend = (0.32 if span <= 2.0 else 0.25) * (1 if top else -1)
        rad = -bend if pb[0] > pa[0] else bend
        pct = float(values["pole"][k])
        start = (pa[0], pa[1] + lift)
        end = (pb[0], pb[1] + lift)
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=2.6,head_width=1.6",
                color=OPEN_CMAP(NORM(pct)),
                lw=0.9 + 2.4 * pct / 100.0,
                shrinkA=4.0,
                shrinkB=4.0,
                zorder=2,
            )
        )
        dx, dy = end[0] - start[0], end[1] - start[1]
        apex = ((start[0] + end[0]) / 2.0 + 0.5 * rad * dy, (start[1] + end[1]) / 2.0 - 0.5 * rad * dx)
        _pct_text(ax, apex, pct, color="#b2182b")
    for mon, (x, y) in SPOT.items():
        face = POLE1 if y > 0.5 else POLE2
        edge = "black" if mon in (0, 4) else "white"
        ax.add_patch(Circle((x, y), 0.2, facecolor=face, edgecolor=edge, lw=1.0 if mon in (0, 4) else 0.6, zorder=4))
        ax.text(x, y, str(mon), color="white", ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=5)
    ax.add_patch(Circle((4.0, 1.0), 0.2, facecolor="white", edgecolor=POLE1, lw=0.6, ls="--", zorder=4))
    ax.text(4.0, 1.0, "1", color=POLE1, ha="center", va="center", fontsize=6.0, zorder=5)


def _canonical_values(profile: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for kind in ("pole", "eq", "d1"):
        part = profile[profile["kind"] == kind].sort_values("index")
        out[kind] = part["pct_open"].to_numpy(dtype=float)
    return out


def plot_metastructures(profile: pd.DataFrame, patterns: pd.DataFrame, out: Path) -> Path:
    _style()
    apo = profile[profile["guest_filter"] == "apo"]
    pat = patterns[patterns["guest_filter"] == "apo"]
    fig, axes = plt.subplots(len(SERIES), len(CLASSES), figsize=(13.2, 8.4))
    for r, cube in enumerate(SERIES):
        sizes = pat[(pat["cohort"] == cube) & pat["group"].isin(CLASSES)].drop_duplicates("group")
        total = float(sizes["n_group"].sum())
        for c, cls in enumerate(CLASSES):
            ax = axes[r, c]
            part = apo[(apo["cohort"] == cube) & (apo["group"] == cls)]
            if part.empty:
                ax.axis("off")
                continue
            draw_motif(ax, _canonical_values(part))
            share = 100.0 * float(sizes.loc[sizes["group"] == cls, "n_group"].iloc[0]) / total
            top = pat[(pat["cohort"] == cube) & (pat["group"] == cls)].sort_values("rank").iloc[0]
            ax.set_title(f"{cls}  {share:.1f}% of apo frames", fontsize=8.0, fontweight="bold", pad=1.5)
            note = f"top pattern {top['pattern']}: {top['pct_of_group']:.0f}% of {cls}"
            ax.text(0.8, -0.88, note, ha="center", va="center", fontsize=5.8, color="0.3")
        axes[r, 0].text(
            -3.4, 0.5, _cube_title(cube).replace(" (", "\n("), rotation=90, ha="center", va="center",
            fontsize=8.5, fontweight="bold", linespacing=1.1,
        )
    fig.subplots_adjust(left=0.045, right=0.9, top=0.89, bottom=0.02, wspace=0.03, hspace=0.3)
    cax = fig.add_axes([0.915, 0.55, 0.012, 0.3])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=OPEN_CMAP), cax=cax)
    cb.set_label("cation–π ≥ 6.5 Å (% of class frames)", fontsize=7.5)
    cax2 = fig.add_axes([0.915, 0.15, 0.012, 0.3])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=LONG_CMAP), cax=cax2)
    cb2.set_label("d1 ≥ 7.0 Å (% of class frames)", fontsize=7.5)
    fig.suptitle(
        "Atom-level metastructures (apo frames), relabelled so the long d1 edge, or the single open donor in B, sits at the centre: "
        "monomer 0 (outlined, top) is its R2 end, monomer 4 (outlined, bottom) its R3 end\n"
        "blue: pole-1 monomers · orange: pole-2 monomers · line: belt edge (d1) · arc: pole Py⁺ → Ph of the pole neighbour · "
        "dot: equatorial Py⁺ → Ph across that edge · numbers: % open (red) or long (purple), shown at ≥ 15%\n"
        "pattern = long d1 edges / open pole π / open eq π in this frame (E0 edge; P0 R2-end donor, P4 R3-end donor, "
        "P2 / P3 R2- / R3-end acceptor, P1 / P5 far; Q2 eq π of the edge)",
        fontsize=8.0,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


PATH_ORDER = {
    "open": (
        ("R3 donor, R2 donor, then d1 (open)", "R3 donor, R2 donor, d1", "#d7191c"),
        ("R3 donor, d1, then R2 donor (open)", "R3 donor, d1, R2 donor", "#f46d43"),
        ("R3 donor alone (open)", "R3 donor alone (R2 never opens)", "#fdae61"),
        ("both donors same ps, then d1 (open)", "both donors same ps", "#ffffbf"),
        ("R2 donor, R3 donor, then d1 (open)", "R2 donor, R3 donor, d1", "#2c7bb6"),
        ("R2 donor, d1, then R3 donor (open)", "R2 donor, d1, R3 donor", "#74add1"),
        ("R2 donor alone (open)", "R2 donor alone", "#abd9e9"),
        ("d1 before both donors (open)", "d1 first", "0.6"),
    ),
    "close": (
        ("R2 donor, d1, then R3 donor (close)", "R2 donor closes, d1, R3 donor", "#2c7bb6"),
        ("R3 donor alone (close)", "R3 donor alone (R2 never opened)", "#fdae61"),
        ("d1 before both donors (close)", "d1 first, both donors open", "0.6"),
        ("R3 donor closed before d1 (close)", "R3 donor closed first", "#d7191c"),
    ),
}


def plot_edge_order(events: pd.DataFrame, paths: pd.DataFrame, min_dwell: int, out: Path) -> Path:
    _style()
    keep = events[
        (events["dwell_before_ps"] >= min_dwell)
        & (events["dwell_after_ps"] >= min_dwell)
        & (events["n_long_other"] == 0)
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    ax = axes[0]
    ypos = np.arange(len(SERIES))[::-1]
    for y, cube in zip(ypos, SERIES):
        part = keep[(keep["cohort"] == cube) & (keep["event"] == "open")]
        for dy, col, color, name in ((0.18, "P4", "#d7191c", "R3-end donor"), (-0.18, "P0", "#2c7bb6", "R2-end donor")):
            lag = part[f"{col}_lag_ps"].to_numpy(dtype=float)
            in_episode = ac.open_in_episode(
                lag, part[f"{col}_state"].to_numpy(), part["dwell_before_ps"], part["dwell_after_ps"], to_open=True
            )
            lag = lag[in_episode & np.isfinite(lag)]
            if lag.size == 0:
                continue
            clipped = np.clip(lag, -1000, 1000)
            jitter = np.random.default_rng(0).uniform(-0.07, 0.07, size=clipped.size)
            ax.scatter(clipped, y + dy + jitter, s=5, color=color, alpha=0.45, lw=0, label=name if y == ypos[0] else None)
            ax.plot([np.median(lag)] * 2, [y + dy - 0.13, y + dy + 0.13], color=color, lw=2.0)
        ax.text(1040, y, f"n={len(part)}", va="center", fontsize=6.5, color="0.3")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([_cube_title(c) for c in SERIES])
    ax.set_xlim(-1050, 1150)
    ax.set_xlabel("donor opening − d1 opening (ps), donors open while d1 is long; clipped at ±1000")
    ax.set_title("(a) when each edge donor opens, relative to d1 ≥ 7 Å")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.5, frameon=False, ncol=2, markerscale=2.5)
    for ax, event, title in ((axes[1], "open", "(b) order on opening"), (axes[2], "close", "(c) order on closing")):
        sub = paths[(paths["event"] == event) & (paths["min_dwell_ps"] == min_dwell)]
        for y, cube in zip(ypos, SERIES):
            left = 0.0
            part = sub[sub["cohort"] == cube].set_index("path")
            n = int(part["n_total"].iloc[0]) if not part.empty else 0
            for key, label, color in PATH_ORDER[event]:
                pct = float(part["pct"].get(key, 0.0)) if not part.empty else 0.0
                ax.barh(y, pct, left=left, color=color, edgecolor="white", lw=0.4, label=label if y == ypos[0] else None)
                if pct >= 9:
                    ax.text(left + pct / 2, y, f"{pct:.0f}", ha="center", va="center", fontsize=6.5)
                left += pct
            ax.text(101, y, f"n={n}", va="center", fontsize=6.5, color="0.3")
        ax.set_yticks(ypos)
        ax.set_yticklabels([])
        ax.set_xlim(0, 112)
        ax.set_xlabel("% of single-edge d1 switches")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.3, frameon=False, ncol=2)
    fig.suptitle(
        f"Edge donors around each d1 switch (hysteresis: π open ≥ 6.5 / closed < 5.0 Å, d1 long ≥ 7.0 / short < 5.5 Å; "
        f"≥ {min_dwell} ps either side; no other long d1)",
        fontsize=8.5,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_cluster_contacts(contacts: pd.DataFrame, catalog: Path, out: Path) -> Path:
    _style()
    signatures = _signatures()
    clusters = pd.read_csv(catalog / "clusters_ranked.csv")
    symmetry = pd.read_csv(catalog / "all_cluster_symmetry.csv")
    belts = pd.read_csv(catalog / "min_share_0" / "segment_belt.csv")
    columns = (
        [f"pct_open {ac.contact_label('pole', k)}" for k in range(6)]
        + [f"pct_open {ac.contact_label('eq', k)}" for k in range(6)]
        + [f"pct_open {ac.contact_label('d1', k)}" for k in range(6)]
    )
    names = [c.removeprefix("pct_open ") for c in columns]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6))
    for ax, cube in zip(axes.ravel(), SERIES):
        order, _ = signatures.panel_b_table(clusters, symmetry, belts, cube)
        labels = [int(v) for v in order["cluster_label"]]
        part = contacts[contacts["cohort"] == cube].set_index("cluster_label").loc[labels]
        matrix = part[columns].to_numpy(dtype=float)
        ax.imshow(matrix[:, :12], cmap=OPEN_CMAP, norm=NORM, aspect="auto", extent=(-0.5, 11.5, len(labels) - 0.5, -0.5))
        ax.imshow(matrix[:, 12:], cmap=LONG_CMAP, norm=NORM, aspect="auto", extent=(11.5, 17.5, len(labels) - 0.5, -0.5))
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] >= 20:
                    ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=5.5, color="white" if matrix[i, j] >= 60 else INK)
        ax.set_xlim(-0.5, 17.5)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        for x in (5.5, 11.5):
            ax.axvline(x, color="white", lw=2.0)
        ax.set_xticks(range(18))
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=5.8)
        ticks = [f"{str(t).replace(chr(10), ' ')}  (A{a:.0f} B{b:.0f} C1 {c1:.0f} C2 {c2:.0f})" for t, a, b, c1, c2 in zip(part["tick"], part["pct_A"], part["pct_B"], part["pct_C1"], part["pct_C2"])]
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(ticks, fontsize=6.3)
        ax.set_title(f"{_cube_title(cube)}, k = {len(labels)}")
    fig.suptitle(
        "Open share of every contact inside each selected-k cluster (all frames; pole π and eq π ≥ 6.5 Å, d1 ≥ 7.0 Å). "
        "Row text: Figure 4b tick and Murata class shares (%).",
        fontsize=9,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    args = parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    with RunContext.from_namespace(args, name="plot_atomic_contacts"):
        profile = pd.read_csv(in_dir / "class_profile.csv")
        patterns = pd.read_csv(in_dir / "patterns.csv")
        events = pd.read_csv(in_dir / "edge_events.csv")
        paths = pd.read_csv(in_dir / "edge_event_paths.csv")
        contacts = pd.read_csv(in_dir / "cluster_contacts.csv")
        written = [
            plot_metastructures(profile, patterns, out_dir / "atomic_metastructures.png"),
            plot_edge_order(events, paths, 20, out_dir / "atomic_edge_order.png"),
            plot_cluster_contacts(contacts, Path(args.catalog_dir), out_dir / "atomic_cluster_contacts.png"),
        ]
        for path in written:
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
