"""Make the result figures from the training logs in exp/.

Run with:  uv run plot_results.py lunar        (one experiment)
           uv run plot_results.py              (every experiment that has logs)

Each run folder is exp/<env>_<exp_name>_sd<seed>_<date>_<time>/log.csv.
Runs of the same exp_name with different seeds are drawn as the mean (line) and the
min-max range over seeds (shaded band). If a seed was run more than once, the newest is used.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Saved runs ship in results/runs; your own runs go to exp/. The newest run per seed wins.
EXP_DIRS = [Path("results/runs"), Path("exp")]
OUT_DIR = Path("results")

# fixed categorical order (blue, orange, aqua, yellow, magenta): a colour follows the variant
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT_GREY = "#666666"
REF_GREY = "#999999"
RETURN = "Eval_AverageReturn"

# One entry per experiment. Each panel plots `metric` (default: eval return) for its runs,
# where a run is (exp_name, legend label). None keeps a colour slot empty, so a variant
# keeps the same colour in every panel.
EXPERIMENTS = {
    "cartpole": {
        "env": "CartPole-v1",
        "title": "CartPole-v1: DQN",
        "target": 500,
        "panels": {
            "Eval return (greedy)": {"runs": [
                ("dqn_300k", "300K steps"),
                ("dqn", "100K steps, seed 1"),
                ("dqn_seed2", "100K steps, seed 2"),
                ("dqn_tup250", "100K steps, target update every 250"),
            ]},
            "Mean Q(s, a) on replay batches": {"metric": "q_values", "ylabel": "Q", "runs": [
                ("dqn_300k", "300K steps"),
                ("dqn", "100K steps, seed 1"),
                ("dqn_seed2", "100K steps, seed 2"),
                ("dqn_tup250", "100K steps, target update every 250"),
            ]},
        },
    },
    "mspacman": {
        "env": "MsPacmanNoFrameskip-v4",
        "title": "MsPacman: Double DQN from pixels",
        "panels": {
            "Eval return (greedy)": {"runs": [("dqn", "Double DQN")]},
            "Mean Q(s, a) on replay batches": {"metric": "q_values", "ylabel": "Q", "smooth": 10, "runs": [
                ("dqn", "Double DQN")]},
        },
    },
    "lunar": {
        "env": "LunarLander-v2",
        "title": "LunarLander-v2: DQN vs Double DQN (3 seeds each; line = mean, band = min–max)",
        "target": 200,
        "panels": {
            "Eval return (greedy)": {"runs": [
                ("vanilla_dqn", "DQN"), ("double_dqn", "Double DQN")]},
            "Mean Q(s, a) on replay batches": {"metric": "q_values", "ylabel": "Q", "smooth": 10, "runs": [
                ("vanilla_dqn", "DQN"), ("double_dqn", "Double DQN")]},
        },
    },
    "pendulum": {
        "env": "InvertedPendulum-v4",
        "title": "InvertedPendulum-v4: SAC sanity check",
        "target": 1000,
        "panels": {
            "Eval return": {"runs": [("sac", "SAC, α = 0.1"), ("sac_autotune", "SAC, learned α")]},
            "Mean Q(s, a)": {"metric": "q_values", "ylabel": "Q", "runs": [
                ("sac", "SAC, α = 0.1"), ("sac_autotune", "SAC, learned α")]},
        },
    },
    "halfcheetah": {
        "env": "HalfCheetah-v4",
        "title": "HalfCheetah-v4: SAC",
        "panels": {
            "Eval return": {"runs": [("sac", "α = 0.1"), ("sac_autotune", "learned α")]},
            "Temperature α": {"metric": "temperature", "ylabel": "α", "runs": [
                ("sac", "α = 0.1"), ("sac_autotune", "learned α")]},
        },
    },
    "hopper": {
        "env": "Hopper-v4",
        "title": "Hopper-v4: SAC, single Q vs clipped double Q",
        "panels": {
            "Eval return": {"runs": [("sac_singleq", "single Q (mean)"), ("sac_clipq", "clipped double Q (min)")]},
            "Mean Q(s, a)": {"metric": "q_values", "ylabel": "Q", "smooth": 10, "runs": [
                ("sac_singleq", "single Q (mean)"), ("sac_clipq", "clipped double Q (min)")]},
        },
    },
}


def find_runs(env: str, exp_name: str) -> list[Path]:
    """Newest exp/<env>_<exp_name>_sd<seed>_<time> folder for each seed."""
    pattern = re.compile(rf"^{re.escape(env)}_{re.escape(exp_name)}_sd(\d+)_(\d{{8}}_\d{{6}})$")
    newest: dict[str, tuple[str, Path]] = {}
    for p in (q for d in EXP_DIRS if d.is_dir() for q in d.iterdir()):
        m = pattern.match(p.name)
        if m and (p / "log.csv").exists() and (m[1] not in newest or m[2] > newest[m[1]][0]):
            newest[m[1]] = (m[2], p)
    return [p for _, p in sorted(newest.values())]


def read_metric(run_dir: Path, metric: str, smooth: int = 1) -> pd.Series:
    """metric indexed by env step (rows where it was logged), optionally a rolling mean."""
    df = pd.read_csv(run_dir / "log.csv")
    if metric not in df:
        return pd.Series(dtype=float)
    s = df.dropna(subset=[metric]).groupby("step")[metric].mean()
    return s.rolling(smooth, min_periods=1).mean() if smooth > 1 else s


def style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("environment steps (thousands)", color=TEXT_GREY)
    ax.set_ylabel(ylabel, color=TEXT_GREY)
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_experiment(key: str, cfg: dict) -> bool:
    panels = cfg["panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2))
    axes = [axes] if len(panels) == 1 else list(axes)
    print(f"\n{key}: {cfg['title']}")
    anything = False

    for ax, (panel_title, spec) in zip(axes, panels.items()):
        metric = spec.get("metric", RETURN)
        for color, run in zip(COLORS, spec["runs"]):
            if run is None:
                continue
            exp_name, label = run
            series = [read_metric(p, metric, spec.get("smooth", 1)) for p in find_runs(cfg["env"], exp_name)]
            series = [s for s in series if len(s)]
            if not series:
                continue
            anything = True
            table = pd.concat(series, axis=1).sort_index().interpolate(limit_area="inside")
            x = table.index.to_numpy() / 1000
            n = len(series)
            ax.plot(x, table.mean(axis=1), color=color, linewidth=2, label=f"{label} ({n} seeds)" if n > 1 else label)
            if n > 1:
                ax.fill_between(x, table.min(axis=1), table.max(axis=1), color=color, alpha=0.15, linewidth=0)
            if metric == RETURN:
                finals = [s.iloc[-1] for s in series]
                last5 = [s.tail(5).mean() for s in series]
                print(f"  {label:38s} seeds {n}  final {np.mean(finals):8.1f}  mean of last 5 evals {np.mean(last5):8.1f}"
                      f"  best {max(s.max() for s in series):8.1f}  steps {int(max(s.index.max() for s in series))}")
        if metric == RETURN and cfg.get("target"):
            ax.axhline(cfg["target"], color=REF_GREY, linestyle="--", linewidth=1)
            ax.text(ax.get_xlim()[0], cfg["target"], f" {cfg['target']}", va="bottom", fontsize=8, color=TEXT_GREY)
        style(ax, panel_title, "average return" if metric == RETURN else spec.get("ylabel", metric))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9, loc=spec.get("legend_loc", "best"))

    if not anything:
        plt.close(fig)
        print("  no logs yet, skipped")
        return False
    fig.suptitle(cfg["title"], x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{key}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")
    return True


def main() -> None:
    keys = sys.argv[1:] or list(EXPERIMENTS)
    for key in keys:
        plot_experiment(key, EXPERIMENTS[key])


if __name__ == "__main__":
    main()
