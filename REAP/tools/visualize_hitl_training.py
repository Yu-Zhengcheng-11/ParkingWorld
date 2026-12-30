"""
HITL Training Visualization: Parking success rate and reward curves (RL-only episodes).

Reads hitl_stats.json and plots (only episodes without human intervention):
  1. Parking reward curve (sliding average, x=RL-only episode count, y=reward)
  2. Parking success rate curve (sliding average, x=RL-only episode count, y=success rate)
  3. Human intervention frequency (auxiliary)

Usage:
    python tools/visualize_hitl_training.py --log_dir <path_to_log_dir> [--window 50] [--interval 5]

Auto-refresh every --interval seconds. Ctrl+C to stop.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Use ASCII-safe font to avoid rendering issues on some systems
plt.rcParams["font.family"] = "DejaVu Sans"


def sliding_average(data, window):
    if not data:
        return []
    return [float(np.mean(data[max(0, i - window + 1):i + 1])) for i in range(len(data))]


def load_stats(log_dir):
    path = os.path.join(log_dir, "hitl_stats.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def plot_hitl(stats, window, save_path, skip_first_episodes=10):
    """Plot HITL training curves. Skip first skip_first_episodes for reward/success
    (sliding average needs enough samples)."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), dpi=100)
    fig.suptitle("HITL Training Monitor (RL-only episodes)", fontsize=14, fontweight="bold")

    rl_rewards = stats.get("rl_only_rewards", [])
    rl_success = stats.get("rl_only_success", [])
    intervention_counts = stats.get("human_intervention_counts", [])
    had_intervention = stats.get("episode_had_intervention", [])

    # Skip first N episodes: sliding average has too few samples
    start_idx = min(skip_first_episodes, len(rl_rewards)) if rl_rewards else 0
    start_idx_sr = min(skip_first_episodes, len(rl_success)) if rl_success else 0

    # --- Panel 1: Reward curve (RL-only, sliding average) ---
    ax1 = axes[0]
    if rl_rewards and len(rl_rewards) > start_idx:
        smoothed = sliding_average(rl_rewards, window)
        # Plot from episode (start_idx+1) onwards
        plot_rewards = smoothed[start_idx:]
        episodes = list(range(start_idx + 1, len(smoothed) + 1))
        ax1.plot(episodes, plot_rewards, color="steelblue", linewidth=1.5, label=f"Reward (window={window})")
        ax1.fill_between(episodes, plot_rewards, alpha=0.15, color="steelblue")
        ax1.set_xlabel("RL-only Episode Count")
        ax1.set_ylabel("Reward")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)
    ax1.set_title(f"Parking Reward Curve (RL-only, {len(rl_rewards)} episodes)")

    # --- Panel 2: Success rate curve (RL-only, sliding average) ---
    ax2 = axes[1]
    if rl_success and len(rl_success) > start_idx_sr:
        smoothed_sr = sliding_average(rl_success, window)
        plot_sr = smoothed_sr[start_idx_sr:]
        episodes_sr = list(range(start_idx_sr + 1, len(smoothed_sr) + 1))
        ax2.plot(episodes_sr, plot_sr, color="forestgreen", linewidth=1.5, label=f"Success rate (window={window})")
        ax2.fill_between(episodes_sr, plot_sr, alpha=0.15, color="forestgreen")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_xlabel("RL-only Episode Count")
        ax2.set_ylabel("Success Rate")
        ax2.legend(loc="upper left")
        ax2.grid(True, alpha=0.3)
    ax2.set_title(f"Parking Success Rate (RL-only, {len(rl_success)} episodes)")

    # --- Panel 3: Human intervention (auxiliary) ---
    ax3 = axes[2]
    if intervention_counts:
        total_eps = len(intervention_counts)
        x = list(range(total_eps))
        colors = ["tomato" if h else "lightgray" for h in had_intervention]
        ax3.bar(x, intervention_counts, color=colors, width=1.0, edgecolor="none")
        ax3.set_ylabel("Human Intervention Steps")
        ax3.set_xlabel("Episode (all)")
        ax3.grid(True, alpha=0.3, axis="y")

        n_intervened = sum(had_intervention)
        ax3.set_title(f"Human Intervention ({n_intervened}/{total_eps} episodes intervened)")

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="HITL Training Visualization")
    parser.add_argument("--log_dir", type=str, required=True, help="Path to HITL training log directory")
    parser.add_argument("--window", type=int, default=50, help="Sliding average window size")
    parser.add_argument("--skip_episodes", type=int, default=10, help="Skip first N episodes (sliding avg needs samples)")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Plot once and exit (no auto-refresh)")
    args = parser.parse_args()

    save_path = os.path.join(args.log_dir, "hitl_training_curves.png")

    print(f"[HITL Visualizer] Monitoring: {args.log_dir}")
    print(f"  Output: {save_path}")
    print(f"  Window: {args.window}, Skip first: {args.skip_episodes}, Interval: {args.interval}s")

    if args.once:
        stats = load_stats(args.log_dir)
        if stats is None:
            print("No hitl_stats.json found. Waiting for training to start...")
            return
        plot_hitl(stats, args.window, save_path, skip_first_episodes=args.skip_episodes)
        print(f"  Saved to {save_path}")
        return

    try:
        while True:
            stats = load_stats(args.log_dir)
            if stats is not None:
                plot_hitl(stats, args.window, save_path, skip_first_episodes=args.skip_episodes)
                n_total = len(stats.get("all_rewards", []))
                n_rl = len(stats.get("rl_only_rewards", []))
                print(f"\r  [Updated] Total episodes: {n_total}, RL-only: {n_rl}, "
                      f"Saved: {save_path}", end="", flush=True)
            else:
                print(f"\r  Waiting for hitl_stats.json...", end="", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[HITL Visualizer] Stopped.")


if __name__ == "__main__":
    main()
