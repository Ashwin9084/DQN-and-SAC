"""Render one evaluation episode of each trained agent in exp/ as a GIF.

Run with:  uv run render_videos.py                  (every finished run in exp/)
           uv run render_videos.py dqn_300k         (only runs whose exp_name contains this)

Each run folder holds flags.json (which names its YAML config) and agent.pt (the final
weights), so the agent is rebuilt from the same config the run used and the weights are
loaded. Actions are greedy, exactly like Eval_AverageReturn during training. One
random-policy GIF per env is also made as a "before training" reference.
If the same exp_name was run more than once, the newest run is used.

Output: results/media/<env>_<exp_name>.gif and results/media/<env>_random.gif
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless MuJoCo rendering (needed on WSL)

import gym
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from dqn_sac.agents.dqn_agent import DQNAgent
from dqn_sac.agents.sac_agent import SoftActorCritic
from dqn_sac.configs import dqn_config, sac_config
from dqn_sac.infrastructure import pytorch_util as ptu

# Saved runs ship in results/runs; your own runs go to exp/. The newest run per seed wins.
EXP_DIRS = [Path("results/runs"), Path("exp")]
OUT_DIR = Path("results/media")
SEED = 0             # same start state for every agent of an env, so GIFs are comparable
MAX_FRAMES = 300     # longer episodes keep every k-th frame (played k× faster) to fit
WIDTH = 320          # GIF width in pixels; height keeps the aspect ratio
FOOTER = 26          # pixels of caption strip under each frame

RUN_RE = re.compile(r"^(?P<env>.+?-v\d+)_(?P<exp>.+)_sd(?P<seed>\d+)_(?P<time>\d{8}_\d{6})$")


def latest_runs(filter_text: str | None) -> list[Path]:
    """Newest finished run folder (agent.pt exists) per (env, exp_name, seed)."""
    newest: dict[tuple[str, str, str], tuple[str, Path]] = {}
    for p in (q for d in EXP_DIRS if d.is_dir() for q in d.iterdir()):
        m = RUN_RE.match(p.name)
        if not m or not (p / "agent.pt").exists():
            continue
        if filter_text and filter_text not in p.name:
            continue
        key = (m["env"], m["exp"], m["seed"])
        if key not in newest or m["time"] > newest[key][0]:
            newest[key] = (m["time"], p)
    return [p for _, p in sorted(newest.values(), key=lambda tp: tp[1].name)]


def load_agent(run_dir: Path, env: gym.Env):
    """Rebuild the agent from the run's YAML config (as run_dqn.py / run_sac.py do) and load agent.pt.

    DQN acts greedily and SAC samples from its actor: both exactly as in their evaluation.
    """
    flags = json.loads((run_dir / "flags.json").read_text())
    cfg_kwargs = yaml.safe_load(Path(flags["config_file"]).read_text())
    base = cfg_kwargs.pop("base_config")
    if base in sac_config.configs:
        config = sac_config.configs[base](**cfg_kwargs)
        agent = SoftActorCritic(env.observation_space.shape, env.action_space.shape[0], **config["agent_kwargs"])
        act = agent.get_action
    else:
        config = dqn_config.configs[base](**cfg_kwargs)
        agent = DQNAgent(env.observation_space.shape, env.action_space.n, **config["agent_kwargs"])
        act = lambda ob: agent.get_action(ob, epsilon=0.0)
    agent.load_state_dict(torch.load(run_dir / "agent.pt", map_location="cpu"))
    agent.eval()
    return act


def rollout_frames(env: gym.Env, act) -> tuple[list[np.ndarray], float, int]:
    """Play one episode with act(ob) -> action. Returns (frames, return, length)."""
    ob = env.reset(seed=SEED)
    env.action_space.seed(SEED)
    frames, total, steps, done = [], 0.0, 0, False
    while not done:
        ale = getattr(env.unwrapped, "ale", None)  # Atari: read the emulator screen directly
        img = Image.fromarray(ale.getScreenRGB() if ale is not None else env.render())
        frames.append(np.asarray(img.resize((WIDTH, round(img.height * WIDTH / img.width)))))
        ob, rew, done, _ = env.step(act(ob))
        total += rew
        steps += 1
    return frames, total, steps


def save_gif(frames: list[np.ndarray], caption: str, path: Path, fps: float) -> None:
    """Add a caption strip under each frame and write the GIF."""
    k = max(1, -(-len(frames) // MAX_FRAMES))  # ceil division: keep every k-th frame
    speed = f" | {k}x speed" if k > 1 else ""
    out = []
    for i in range(0, len(frames), k):
        img = Image.fromarray(frames[i])
        canvas = Image.new("RGB", (img.width, img.height + FOOTER), "white")
        canvas.paste(img, (0, 0))
        ImageDraw.Draw(canvas).text((6, img.height + 7), f"{caption} | step {i + 1}{speed}", fill=(60, 60, 60))
        out.append(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[0].save(path, save_all=True, append_images=out[1:], duration=round(1000 * k / fps), loop=0)


def make_env(env_name: str) -> tuple[gym.Env, float]:
    if "NoFrameskip" in env_name:  # Atari: the agent sees the same preprocessed, frame-stacked input as in training
        from dqn_sac.infrastructure.atari_wrappers import wrap_deepmind
        env = wrap_deepmind(gym.make(env_name))
        return env, 15.0  # one agent step = 4 emulator frames at 60 Hz
    env = gym.make(env_name, render_mode="single_rgb_array")
    fps = 1 / env.dt if hasattr(env, "dt") else env.metadata.get("render_fps", 30)
    return env, fps


def main() -> None:
    ptu.init_gpu(use_gpu=False)   # rendering is cheap; leave the GPU to training
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    filter_text = sys.argv[1] if len(sys.argv) > 1 else None
    runs = latest_runs(filter_text)
    if not runs:
        print("No finished runs found.")
        return

    done_random = set()
    for run_dir in runs:
        m = RUN_RE.match(run_dir.name)
        env_name, exp_name, seed = m["env"], m["exp"], m["seed"]
        env, fps = make_env(env_name)

        if env_name not in done_random:
            frames, ret, length = rollout_frames(env, lambda ob: env.action_space.sample())
            path = OUT_DIR / f"{env_name}_random.gif"
            save_gif(frames, f"random | return {ret:.0f}", path, fps)
            print(f"{'random':24s} return {ret:8.1f}  length {length:5d}  -> {path}")
            done_random.add(env_name)

        frames, ret, length = rollout_frames(env, load_agent(run_dir, env))
        path = OUT_DIR / f"{env_name}_{exp_name}_sd{seed}.gif"
        save_gif(frames, f"{exp_name} | return {ret:.0f}", path, fps)
        print(f"{exp_name + ' sd' + seed:24s} return {ret:8.1f}  length {length:5d}  -> {path}")
        env.close()


if __name__ == "__main__":
    main()
