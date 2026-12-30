"""
Visualize Q(s_priv, a) = min(Q1, Q2) over physical actions (steer rad, speed m/s) from
``*_s_priv.npz`` / optional ``*_meta.json`` (same workflow as evaluate double-T snapshots).

Outputs (``--plot_mode``)::

    ``--out`` may be a **file prefix** or a **directory** (see ``--help`` for ``--out``).

    both / surface3d also write ``{base}_3d_surface.npz`` with arrays ``X`` (steer), ``Y`` (speed),
    ``Z`` (Q), and scalars ``elev``, ``azim`` for ``tools/visualize_3d_q_value.py``.

    both       -> ``{base}_3d.png``, ``{base}_2d.png``, ``{base}_3d_surface.npz``
    surface3d  -> main PNG + ``{base}_3d_surface.npz``
    heatmap2d  -> 2D PNG only (no 3D surface npz)

Interactive 3D::

    python tools/visualize_3d_q_value.py {base}_3d_surface.npz

VRAM: keep ``--chunk`` small (default 8) because ``expand(...).contiguous()`` duplicates BEV maps per batch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.rl_agent.sac_agent import SACAgent
from src.config.configs import TrainConfig


def _load_npz_state_cpu(npz_path: str) -> dict:
    """特权图留在 CPU；按小块送入 GPU，避免整网格一次性占满显存。"""
    z = np.load(npz_path)
    state: dict = {}
    for k in z.files:
        state[k] = torch.from_numpy(np.asarray(z[k])).float()
    return state


def _batched_min_q(
    agent: SACAgent,
    state_cpu: dict,
    actions: torch.Tensor,
    chunk: int,
    device: torch.device,
) -> torch.Tensor:
    """actions: (N, 2) 物理动作，与回放中 critic 输入一致。

    注意：若对 expand 后的张量调用 ``.contiguous()``，会在该 batch 维上**实体复制**
    整幅 occ/psd/target，``chunk`` 过大时极易 OOM（例如 7GB 卡上 chunk=2048 可触发数 GiB 分配）。
    """
    n = actions.shape[0]
    outs = []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        m = end - start
        chunk_actions = actions[start:end]
        sd = {}
        for k, v in state_cpu.items():
            if isinstance(v, torch.Tensor):
                v1 = v.to(device, non_blocking=True)
                rep = v1.expand(m, *v1.shape[1:]).contiguous()
                sd[k] = rep
            else:
                sd[k] = v
        with torch.inference_mode():
            q1, _ = agent.sac_critic1.get_q_value(sd, chunk_actions)
            q2, _ = agent.sac_critic2.get_q_value(sd, chunk_actions)
        q = torch.minimum(q1, q2).view(-1)
        outs.append(q.detach().float().cpu())
        del sd, chunk_actions, q1, q2, q
    return torch.cat(outs, dim=0)


def _out_root_ext(out_path: str) -> tuple:
    root, ext = os.path.splitext(out_path)
    if not ext:
        return out_path, ".png"
    return root, ext


def _resolve_output_layout(out: str, npz_path: str) -> dict:
    """
    File mode: ``--out`` is a file path (e.g. ``/tmp/q.png`` -> root+suffix for both mode).
    Directory mode: existing directory, or path ending with ``/`` / ``\\\\`` (mkdir if needed);
    filenames use the basename of ``npz_path`` without ``.npz``.
    """
    raw = out.strip()
    trimmed = raw.rstrip(os.sep)
    if not trimmed:
        trimmed = "."

    ends_with_sep = bool(raw) and (raw.endswith(os.sep) or raw.endswith("\\"))
    expanded = os.path.expanduser(trimmed)
    is_dir = os.path.isdir(expanded) or ends_with_sep

    if is_dir:
        os.makedirs(expanded, exist_ok=True)
        stem = os.path.splitext(os.path.basename(npz_path))[0]
        return {"kind": "dir", "directory": expanded, "stem": stem}

    root, ext = _out_root_ext(expanded)
    return {"kind": "file", "root": root, "ext": ext}


def _build_figure_3d(
    STEER: np.ndarray,
    SPEED: np.ndarray,
    Q: np.ndarray,
    qmin: float,
    qmax: float,
    cmap: str,
    elev: float,
    azim: float,
    figsize: tuple = (9.5, 7.5),
):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=figsize)
    ax3d = fig.add_subplot(111, projection="3d")
    surf = ax3d.plot_surface(
        STEER,
        SPEED,
        Q,
        cmap=cmap,
        vmin=qmin,
        vmax=qmax,
        linewidth=0.15,
        antialiased=True,
        rstride=1,
        cstride=1,
        shade=True,
    )
    ax3d.set_xlabel("Steer (rad)")
    ax3d.set_ylabel("Speed (m/s)")
    ax3d.set_zlabel("Q")
    ax3d.set_title("Q=min(Q1,Q2)")
    ax3d.view_init(elev=elev, azim=azim)
    fig.colorbar(surf, ax=ax3d, shrink=0.55, aspect=14, pad=0.08, label="Q")
    fig.tight_layout()
    return fig


def _build_figure_2d(
    Q: np.ndarray,
    qmin: float,
    qmax: float,
    steer_ax: np.ndarray,
    speed_ax: np.ndarray,
    cmap: str,
    figsize: tuple = (8.0, 6.0),
):
    import matplotlib.pyplot as plt

    fig, ax2d = plt.subplots(figsize=figsize)
    im = ax2d.imshow(
        Q,
        origin="lower",
        aspect="auto",
        extent=(steer_ax[0], steer_ax[-1], speed_ax[0], speed_ax[-1]),
        cmap=cmap,
        vmin=qmin,
        vmax=qmax,
    )
    ax2d.set_xlabel("Steer (rad)")
    ax2d.set_ylabel("Speed (m/s)")
    ax2d.set_title("Q=min(Q1,Q2)")
    fig.colorbar(im, ax=ax2d, fraction=0.046, pad=0.04, label="Q")
    fig.tight_layout()
    return fig


def _save_3d_surface_npz(
    npz_path: str,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    elev: float,
    azim: float,
) -> None:
    """Save steer–speed–Q grids for offline 3D plotting (same layout as plot_surface)."""
    np.savez_compressed(
        npz_path,
        X=np.asarray(X, dtype=np.float64),
        Y=np.asarray(Y, dtype=np.float64),
        Z=np.asarray(Z, dtype=np.float64),
        elev=np.float64(elev),
        azim=np.float64(azim),
    )


def main():
    parser = argparse.ArgumentParser(description="Visualize SAC Q from s_priv npz snapshot")
    parser.add_argument("--checkpoint", type=str, required=True, help="SAC checkpoint .pt")
    parser.add_argument("--npz", type=str, required=True, help="Path to *_s_priv.npz")
    parser.add_argument("--meta", type=str, default=None, help="*_meta.json (optional; default next to npz)")
    parser.add_argument(
        "--out",
        type=str,
        default="q_priv_visualization.png",
        help=(
            "Output file path or a directory (existing dir, or path ending with / or Windows \\; "
            "missing dirs are created). Directory mode: {npz_stem}_3d.png, _2d.png, _3d_surface.npz (see docs)."
        ),
    )
    parser.add_argument(
        "--plot_mode",
        type=str,
        choices=("both", "surface3d", "heatmap2d"),
        default="both",
        help="both: 3D PNG, 2D PNG, and {base}_3d_surface.npz (X,Y,Z,Q grid); surface3d: PNG + npz",
    )
    parser.add_argument("--elev", type=float, default=28.0, help="3D view elevation")
    parser.add_argument("--azim", type=float, default=-58.0, help="3D view azimuth")
    parser.add_argument("--n_steer", type=int, default=48, help="Grid points along steer")
    parser.add_argument("--n_speed", type=int, default=48, help="Grid points along speed")
    parser.add_argument(
        "--chunk",
        type=int,
        default=8,
        help="Batch size for Q forward (small to avoid VRAM OOM)",
    )
    parser.add_argument("--device", type=str, default=None, help="cuda:0 or cpu; default from TrainConfig")
    args = parser.parse_args()

    meta_path = args.meta
    if meta_path is None:
        stem = args.npz.replace("_s_priv.npz", "")
        cand = stem + "_meta.json"
        meta_path = cand if os.path.isfile(cand) else None

    cfg = TrainConfig()
    if args.device:
        cfg.agent.device = args.device
    device = torch.device(cfg.agent.device)

    if cfg.agent.policy_type != "sac":
        raise SystemExit(f"SAC only; got policy_type={cfg.agent.policy_type}")

    cfg.agent.agent_ckpt = args.checkpoint
    agent = SACAgent(cfg.agent, use_dropout=False)
    agent.load(args.checkpoint)
    agent.sac_critic1.eval()
    agent.sac_critic2.eval()

    state_cpu = _load_npz_state_cpu(args.npz)

    low = np.array(cfg.env.action.action_space.low, dtype=np.float64)
    high = np.array(cfg.env.action.action_space.high, dtype=np.float64)
    if meta_path and os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        low = np.array(meta["action_space_low"], dtype=np.float64)
        high = np.array(meta["action_space_high"], dtype=np.float64)

    steer_ax = np.linspace(low[0], high[0], args.n_steer, dtype=np.float64)
    speed_ax = np.linspace(low[1], high[1], args.n_speed, dtype=np.float64)
    VV, SS = np.meshgrid(speed_ax, steer_ax, indexing="ij")
    actions_np = np.stack([SS.ravel(), VV.ravel()], axis=1).astype(np.float32)
    actions = torch.from_numpy(actions_np).to(device)

    q_flat = _batched_min_q(agent, state_cpu, actions, chunk=args.chunk, device=device)
    Q = q_flat.numpy().reshape(args.n_speed, args.n_steer)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — 注册 3d 投影

    # Q[i, j] 对应 speed_ax[i]、steer_ax[j]
    n_sp, n_st = Q.shape
    STEER = np.tile(steer_ax, (n_sp, 1))
    SPEED = np.tile(speed_ax[:, np.newaxis], (1, n_st))
    qmin, qmax = float(np.nanmin(Q)), float(np.nanmax(Q))
    if qmax <= qmin:
        qmax = qmin + 1e-6
    cmap = "viridis"

    layout = _resolve_output_layout(args.out, args.npz)
    mode = args.plot_mode

    if layout["kind"] == "dir":
        d = layout["directory"]
        stem = layout["stem"]
        path_3d_png = os.path.join(d, f"{stem}_3d.png")
        path_2d_png = os.path.join(d, f"{stem}_2d.png")
        surface_npz_path = os.path.join(d, f"{stem}_3d_surface.npz")
        path_surface_png = os.path.join(d, f"{stem}.png")
        path_heatmap_only = os.path.join(d, f"{stem}_2d.png")
    else:
        root, ext = layout["root"], layout["ext"]
        ext_use = ext if ext else ".png"
        path_3d_png = root + "_3d.png"
        path_2d_png = root + "_2d.png"
        surface_npz_path = root + "_3d_surface.npz"
        path_surface_png = root + ext_use
        path_heatmap_only = root + ext_use

    if mode == "heatmap2d":
        fig2d = _build_figure_2d(Q, qmin, qmax, steer_ax, speed_ax, cmap)
        out_img = path_heatmap_only
        fig2d.savefig(out_img, dpi=160, bbox_inches="tight")
        plt.close(fig2d)
        print(f"Saved: {out_img}")
    elif mode == "surface3d":
        fig3d = _build_figure_3d(STEER, SPEED, Q, qmin, qmax, cmap, args.elev, args.azim)
        out_img = path_surface_png
        fig3d.savefig(out_img, dpi=160, bbox_inches="tight")
        plt.close(fig3d)
        _save_3d_surface_npz(surface_npz_path, STEER, SPEED, Q, args.elev, args.azim)
        print(f"Saved: {out_img}")
        print(f"Saved (3D surface arrays X,Y,Z for tools/visualize_3d_q_value.py): {surface_npz_path}")
    else:
        fig3d = _build_figure_3d(STEER, SPEED, Q, qmin, qmax, cmap, args.elev, args.azim)
        fig3d.savefig(path_3d_png, dpi=160, bbox_inches="tight")
        plt.close(fig3d)
        _save_3d_surface_npz(surface_npz_path, STEER, SPEED, Q, args.elev, args.azim)

        fig2d = _build_figure_2d(Q, qmin, qmax, steer_ax, speed_ax, cmap)
        fig2d.savefig(path_2d_png, dpi=160, bbox_inches="tight")
        plt.close(fig2d)

        print(f"Saved: {path_3d_png}")
        print(f"Saved: {path_2d_png}")
        print(f"Saved (3D surface arrays X,Y,Z): {surface_npz_path}")


if __name__ == "__main__":
    main()
