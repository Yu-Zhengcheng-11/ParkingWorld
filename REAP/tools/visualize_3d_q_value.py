#!/usr/bin/env python3
"""
Interactive 3D Q surface from ``*_3d_surface.npz`` produced by ``src.train.visualize_q_priv_snapshot``.

Each ``.npz`` must contain 2D arrays ``X`` (steer), ``Y`` (speed), ``Z`` (Q), and optionally 0-D
``elev`` / ``azim`` (defaults 28, -58).

- **One** file: one surface with a viridis colormap by ``Z``.
- **Several** files (in order): overlaid surfaces on one 3D axes. Expected legend order::

    1st → Correction RL
    2nd → HIL_SERL
    3rd → REAP

Usage::

    python tools/visualize_3d_q_value.py /path/to/stem_3d_surface.npz
    python tools/visualize_3d_q_value.py --surface "/path/a_3d_surface.npz" --backend Qt5Agg
    python tools/visualize_3d_q_value.py corr_3d_surface.npz hil_3d_surface.npz reap_3d_surface.npz

Requires a GUI backend (TkAgg / Qt5Agg / …).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Tuple

import numpy as np

LEGEND_LABELS: Tuple[str, ...] = ("Correction RL", "HIL_SERL", "REAP")
OVERLAY_COLORS: Tuple[str, ...] = (
    "#E74C3C",
    "#3498DB",
    "#27AE60",
    "#9B59B6",
    "#F39C12",
    "#1ABC9C",
    "#E67E22",
    "#34495E",
)


def _legend_label(index: int) -> str:
    if index < len(LEGEND_LABELS):
        return LEGEND_LABELS[index]
    return f"Model {index + 1}"


def load_surface_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    path = os.path.expanduser(os.path.expandvars(path))
    if not path.lower().endswith(".npz"):
        print(
            f"Error: expected a NumPy archive *_3d_surface.npz (got {path!r}). "
            "Regenerate with: python -m src.train.visualize_q_priv_snapshot ...",
            file=sys.stderr,
        )
        sys.exit(1)
    z = np.load(path)
    for key in ("X", "Y", "Z"):
        if key not in z.files:
            print(f"Error: {path!r} missing required array {key!r}.", file=sys.stderr)
            sys.exit(1)
    X = np.asarray(z["X"], dtype=float)
    Y = np.asarray(z["Y"], dtype=float)
    Z = np.asarray(z["Z"], dtype=float)
    elev = float(np.asarray(z["elev"]).reshape(())) if "elev" in z.files else 28.0
    azim = float(np.asarray(z["azim"]).reshape(())) if "azim" in z.files else -58.0
    return X, Y, Z, elev, azim


def _merge_bounds(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    acc: List[float],
) -> None:
    acc[0] = min(acc[0], float(np.nanmin(X)))
    acc[1] = max(acc[1], float(np.nanmax(X)))
    acc[2] = min(acc[2], float(np.nanmin(Y)))
    acc[3] = max(acc[3], float(np.nanmax(Y)))
    acc[4] = min(acc[4], float(np.nanmin(Z)))
    acc[5] = max(acc[5], float(np.nanmax(Z)))


def _collect_paths(args) -> List[str]:
    flags = list(args.surface_flags or [])
    pos = list(args.surface_paths or [])
    paths = flags + pos
    return [os.path.expanduser(os.path.expandvars(p)) for p in paths if p]


def _show_single_surface(path: str, backend: str, elev_override: float | None, azim_override: float | None) -> None:
    import matplotlib

    matplotlib.use(backend)
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    X, Y, Z, elev, azim = load_surface_npz(path)
    if elev_override is not None:
        elev = elev_override
    if azim_override is not None:
        azim = azim_override

    fig = plt.figure(figsize=(10.5, 8.0))
    ax = fig.add_subplot(111, projection="3d")
    zmin, zmax = float(np.nanmin(Z)), float(np.nanmax(Z))
    if zmax <= zmin:
        zmax = zmin + 1e-6
    surf = ax.plot_surface(
        X,
        Y,
        Z,
        cmap="viridis",
        linewidth=0.12,
        antialiased=True,
        rstride=1,
        cstride=1,
        shade=True,
        vmin=zmin,
        vmax=zmax,
    )
    ax.set_xlabel("Steer (rad)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_zlabel("Q")
    ax.set_title("Q=min(Q1,Q2)")
    ax.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, ax=ax, shrink=0.55, aspect=14, pad=0.08, label="Q")
    fig.tight_layout()

    print(f"Loaded: {path}")
    print(f"Backend: {matplotlib.get_backend()} — close the window to exit.")
    plt.show()


def _show_overlay_surfaces(paths: List[str], backend: str, elev_override: float | None, azim_override: float | None) -> None:
    import matplotlib

    matplotlib.use(backend)
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(14.0, 8.5))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[3.2, 1.0], wspace=0.2)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.set_axis_off()
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    bounds = [float("inf"), float("-inf"), float("inf"), float("-inf"), float("inf"), float("-inf")]
    legend_handles = []
    elev0, azim0 = 28.0, -58.0

    for i, path in enumerate(paths):
        X, Y, Z, elev, azim = load_surface_npz(path)
        if i == 0:
            elev0, azim0 = elev, azim
        _merge_bounds(X, Y, Z, bounds)

        color = OVERLAY_COLORS[i % len(OVERLAY_COLORS)]
        ax.plot_surface(
            X,
            Y,
            Z,
            color=color,
            linewidth=0.1,
            antialiased=True,
            rstride=1,
            cstride=1,
            shade=True,
            alpha=0.58,
            edgecolor="0.25",
        )

        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="s",
                markersize=14,
                markerfacecolor=color,
                markeredgecolor="0.35",
                markeredgewidth=0.8,
                alpha=0.85,
                label=_legend_label(i),
            )
        )

    margin = 1e-5
    ax.set_xlim(bounds[0] - margin, bounds[1] + margin)
    ax.set_ylim(bounds[2] - margin, bounds[3] + margin)
    ax.set_zlim(bounds[4] - margin, bounds[5] + margin)

    if elev_override is not None:
        elev0 = elev_override
    if azim_override is not None:
        azim0 = azim_override
    ax.view_init(elev=elev0, azim=azim0)

    ax.set_xlabel("Steer (rad)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_zlabel("Q")
    ax.set_title("Q=min(Q1,Q2) — overlaid surfaces")

    leg = ax_leg.legend(
        handles=legend_handles,
        loc="center",
        fontsize=11,
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        title="Method (file order)",
        title_fontsize=11,
    )
    if leg.get_frame() is not None:
        leg.get_frame().set_edgecolor("0.4")

    fig.text(
        0.5,
        0.02,
        "Curve order: 1st = Correction RL, 2nd = HIL_SERL, 3rd = REAP (when three files are passed).",
        ha="center",
        fontsize=9,
        style="italic",
        transform=fig.transFigure,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.08)

    print("Loaded (overlay):", "\n  ".join(paths))
    print(f"Backend: {matplotlib.get_backend()} — close the window to exit.")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive 3D plot from *_3d_surface.npz (X,Y,Z,Q grids)."
    )
    parser.add_argument(
        "surface_paths",
        nargs="*",
        default=[],
        metavar="NPZ",
        help="One or more *_3d_surface.npz paths, IN ORDER: (1) Correction RL, (2) HIL_SERL, (3) REAP",
    )
    parser.add_argument(
        "--surface",
        action="append",
        default=None,
        dest="surface_flags",
        metavar="PATH",
        help="Append a *_3d_surface.npz (repeat for multiple). Order: all --surface first, then positional.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="TkAgg",
        help="Matplotlib GUI backend (default: TkAgg)",
    )
    parser.add_argument(
        "--elev",
        type=float,
        default=None,
        help="Override 3D view elevation (default: from npz or 28)",
    )
    parser.add_argument(
        "--azim",
        type=float,
        default=None,
        help="Override 3D view azimuth (default: from npz or -58)",
    )
    args = parser.parse_args()

    paths = _collect_paths(args)
    if not paths:
        parser.error("Provide at least one *_3d_surface.npz (positional and/or repeated --surface PATH).")

    for p in paths:
        if not os.path.isfile(p):
            print(f"Error: file not found: {p}", file=sys.stderr)
            sys.exit(1)

    if len(paths) == 1:
        _show_single_surface(paths[0], args.backend, args.elev, args.azim)
    else:
        _show_overlay_surfaces(paths, args.backend, args.elev, args.azim)


if __name__ == "__main__":
    main()
