# 🤖 DQN and Soft Actor-Critic from Scratch

| HalfCheetah: runs upright at full speed | Hopper: hops for the full episode | MsPacman: plays from raw pixels | LunarLander: lands between the flags |
|---|---|---|---|
| ![](results/media/HalfCheetah-v4_sac_sd1.gif) | ![](results/media/Hopper-v4_sac_clipq_sd1.gif) | ![](results/media/MsPacmanNoFrameskip-v4_dqn_sd1.gif) | ![](results/media/LunarLander-v2_double_dqn_sd2.gif) |
| SAC, return 8,462 | SAC with clipped double Q, return 3,157 | Double DQN with a CNN, return 1,500 | Double DQN, return 295 |

A from-scratch PyTorch implementation of the two value-based workhorses of deep RL: **DQN** (with Double DQN, from state vectors and from Atari pixels) for discrete actions and **Soft Actor-Critic** (with a learned temperature and clipped double Q) for continuous control. Both learn off-policy from a replay buffer, so every transition is reused many times. On HalfCheetah, SAC reaches **8,552** in 500K environment steps, where an on-policy PPO implementation trained on the same budget reached about 1,000 and learned to flip onto its back instead of running.

## Results

Each GIF is one evaluation episode of the final policy; long episodes are sped up to fit. Before training:

| | CartPole | LunarLander | MsPacman | InvertedPendulum | HalfCheetah | Hopper |
|---|---|---|---|---|---|---|
| **Random policy** | ![](results/media/CartPole-v1_random.gif) | ![](results/media/LunarLander-v2_random.gif) | ![](results/media/MsPacmanNoFrameskip-v4_random.gif) | ![](results/media/InvertedPendulum-v4_random.gif) | ![](results/media/HalfCheetah-v4_random.gif) | ![](results/media/Hopper-v4_random.gif) |
| return | 18 (pole falls) | −190 (crashes) | 480 (wanders, caught by ghosts) | 5 (pole falls) | −253 (twitches in place) | 20 (falls over) |

### 1. CartPole: DQN and how fast value propagates

![CartPole learning curves](results/cartpole.png)

![](results/media/CartPole-v1_dqn_300k_sd1.gif)

| Run | Final return | First reaches 500 |
|---|---|---|
| 100K steps, target network updated every 1,000 steps (two seeds) | 110 and 389 | never |
| 100K steps, target network updated every 250 steps | 118 | 70K steps |
| **300K steps, target updated every 1,000 steps** | **500** | **160K steps**, then holds to the end |

- **DQN on CartPole is slow, and the reason is the target network.** A balanced pole gets +1 per step, so the true value of a good state is close to 1/(1 − γ) = 100. Each target-network update moves the bootstrapped value roughly one step further along that geometric series, so after k updates Q is about (1 − 0.99ᵏ)/0.01. With an update every 1,000 steps, 100K steps is only 100 backups: Q has reached about 55, and the greedy policy cannot yet tell balancing for 150 steps from balancing for 500 (right panel).
- **Updating the target four times as often makes Q climb four times faster** (the orange curve) and reaches 500 by 70K steps, but the policy is less stable: it drops back to about 120 by the end of the run.
- **Simply training longer works.** With 300K steps, Q keeps climbing and the policy locks onto 500 at 160K steps and stays there.

### 2. LunarLander: DQN vs Double DQN

![LunarLander DQN vs Double DQN](results/lunar.png)

| Variant (3 seeds, 500K steps) | Mean final return | Mean of last 5 evaluations | Mean Q at the end |
|---|---|---|---|
| DQN | 220 | 224 | about 83 |
| Double DQN | 164 | 202 | about 79 |

- **Double DQN keeps its Q-values lower throughout training** (right panel). Plain DQN uses the same network to choose the best next action and to score it, so any noise that makes one action look good also inflates its score: the max over noisy estimates is biased upwards. Double DQN chooses with the online network and scores with the target network, which removes most of that bias.
- **It learns faster early on.** Between 30K and 200K steps the Double DQN mean is ahead almost everywhere.
- **Both solve the task** (200 is the usual threshold), and at the end the two are within seed-to-seed noise of each other. With only three seeds and evaluation returns that swing by 100 or more between evaluations, the final-return gap is not meaningful.

### 3. MsPacman: Double DQN from pixels

![MsPacman Double DQN](results/mspacman.png)

| Run (1M agent steps = 4M frames) | Final evaluation | Mean of last 5 | Best |
|---|---|---|---|
| Double DQN, CNN on 4 stacked 84×84 greyscale frames | 1,457 | 1,576 | 2,297 |

- **The same DQN agent learns from raw pixels.** Only the critic changes: three convolutional layers and a 512-unit layer (the architecture of Mnih et al., 2015) instead of an MLP. The environment wrapper repeats each action for 4 frames, converts to 84×84 greyscale and stacks the last 4 frames, so the network can see which way the ghosts are moving.
- **It is still improving at the end.** The score climbs from the random level of about 200–500 to about 1,500 with peaks above 2,000, close to the 2,311 that DQN reached in the original paper after 50M frames, with about one twelfth of the training.
- **A memory-efficient replay buffer makes this fit in RAM.** Consecutive observations share 3 of their 4 frames, so the buffer stores every frame once and rebuilds the stacks from indices when it samples: about 7 GB for 1M transitions instead of about 56 GB.
- **Rewards are not clipped here** (a pellet is worth 10, a ghost up to 1,600), unlike the original DQN, which clipped them to ±1. Gradient-norm clipping at 10 keeps the rare large TD errors from ghost combos in check, and the agent can still tell a ghost from a pellet. The steady rise of Q to about 140 reflects those larger rewards.

### 4. InvertedPendulum: SAC sanity check

![InvertedPendulum SAC](results/pendulum.png)

| Variant | First reaches 1000 |
|---|---|
| SAC, fixed temperature α = 0.1 | 30K steps |
| SAC, learned α | 25K steps |

Both versions balance the pole for the full 1000 steps within 30K environment steps and hold it there. The same task took the policy-gradient methods close to 100K steps.

### 5. HalfCheetah: SAC with a fixed or learned temperature

![HalfCheetah SAC](results/halfcheetah.png)

| Variant (500K steps) | Final return | Mean of last 5 evaluations |
|---|---|---|
| **α = 0.1 (fixed)** | **8,552** | **8,221** |
| α learned (target entropy −6) | 7,452 | 7,354 |

- **SAC runs properly.** Both policies run upright and fast (top of the page). PPO on the same budget reached about 1,000 by flipping over and scooting on its back.
- **The learned temperature first collapses, then recovers.** α falls from 0.1 to about 0.02 in the first 30K steps, while the policy is still nearly random and its entropy is above the target. As the policy sharpens, its entropy drops below −6, and α climbs back to about 0.11 (right panel).
- **Fixed α = 0.1 ends up slightly ahead.** Tuning α automatically removes a hyperparameter; it does not guarantee a better one. Here 0.1 already happened to be close to where the learned α settled, and the learned run spent its early training with less exploration. This is one seed each, so a gap of about 1,000 is suggestive, not conclusive.

### 6. Hopper: single Q vs clipped double Q

![Hopper SAC](results/hopper.png)

| Critic | Final return | Mean of last 5 evaluations | Best | Episode in the GIF |
|---|---|---|---|---|
| One Q-network | 783 | 840 | 1,113 | falls after 240 steps |
| **Two Q-networks, target = min** | **2,321** | **2,185** | **3,196** | hops for all 1000 steps |

- **Taking the minimum of two critics roughly triples the return.** The single-critic agent never learns to keep its balance for long; the clipped double-Q agent hops through the full episode.
- **Early in training, the single critic is more optimistic.** Around 50K steps both agents score about 400, but the single critic's Q estimate is about 190 against 150 for the clipped one (right panel). That is the overestimation the minimum is designed to remove: the actor follows the gradient of Q, so it is drawn towards actions whose value is overestimated.
- **Late in training, the mean Q-values meet at about 275.** This does not mean the single critic became accurate. With γ = 0.99, Q only looks about 100 steps ahead, and both agents earn about 3 per step while they are upright, so both estimates saturate near 3/(1 − γ) ≈ 300 no matter how long the episode lasts. Once the agent survives 100 steps, the mean Q can no longer show the difference; the return can.
- **The clipped agent's return is noisy** (between 1,000 and 3,200 from one evaluation to the next), which is typical for Hopper with one seed: a small change in the policy decides whether it falls at step 300 or hops for 1000.

## The algorithms

**DQN** learns Q(s, a) for each discrete action and acts greedily on it (ε-greedy during training: ε falls from 1.0 to 0.1 over the first 30% of training, then to 0.02).
- Each update samples a batch of transitions from the replay buffer and regresses Q(s, a) onto the target r + γ (1 − done) max over a′ of Q_target(s′, a′).
- The **target network** is a copy of the Q-network that is refreshed every 1,000 steps, so the regression target does not move with every gradient step.
- **Double DQN** changes one line: the online network picks a′ = argmax Q(s′, ·), and the target network scores it.
- **On Atari**, the Q-network is a CNN, and observations are 4 stacked 84×84 frames stored as bytes in a replay buffer that keeps each frame only once.

**SAC** trains a stochastic tanh-Gaussian actor to maximise reward plus entropy.
- **Critic:** regress Q(s, a) onto r + γ (1 − done) [Q_target(s′, a′) − α log π(a′ | s′)], with a′ sampled from the current actor. The entropy term rewards staying random where randomness costs little.
- **Actor:** maximise Q(s, ã) − α log π(ã | s), where ã is drawn with the reparameterisation trick (`rsample`), so the gradient flows from Q back through the sampled action into the actor's mean and standard deviation.
- **Soft target updates:** the target critics track the critics with Polyak averaging (τ = 0.005) instead of hard copies.
- **Learned temperature:** α is learned through log α, by gradient descent on −log α · (log π + target entropy). α rises when the policy's entropy falls below the target (−action dimension) and falls when it is above.
- **Clipped double Q:** two independent critics; the target uses the smaller of their two estimates.

## Code layout

| Path | What it is |
|---|---|
| `src/dqn_sac/agents/dqn_agent.py` | ε-greedy action, (Double) DQN target, critic update, target-network refresh |
| `src/dqn_sac/agents/sac_agent.py` | Critic targets with entropy bonus, mean / min backups over critics, reparameterised actor update, learned temperature, Polyak averaging |
| `src/dqn_sac/run_dqn.py`, `run_sac.py` | Training loops: act, store, sample a batch, update, evaluate, log |
| `src/dqn_sac/networks/`, `infrastructure/`, `configs/` | MLP critic and actor, replay buffers (including the frame-sharing one for Atari), Atari preprocessing, tanh-Gaussian distribution, schedules, per-environment defaults |
| `experiments/` | One YAML file per run shown above |
| `scripts/` | The commands behind the LunarLander and SAC experiments (runs in parallel) |
| `plot_results.py`, `render_videos.py` | Make the figures and GIFs in `results/` |
| `results/runs/` | Logs and final weights of every run shown above |

## Run it

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.10 (the old gym 0.25 API with MuJoCo and Box2D). Box2D needs `swig` to build:

```bash
sudo apt install swig cmake        # macOS: brew install swig cmake
uv sync
uv sync --extra atari              # optional: Atari (MsPacman); downloads the game ROMs
```

Train a single run from its config:

```bash
uv run src/dqn_sac/run_dqn.py -cfg experiments/dqn/lunarlander.yaml --seed 1
uv run src/dqn_sac/run_sac.py -cfg experiments/sac/hopper_clipq.yaml -ei 10000 -neval 5
```

Or reproduce a whole experiment, then plot and render:

```bash
bash scripts/exp_lunarlander.sh
uv run plot_results.py lunar           # or: cartpole, mspacman, pendulum, halfcheetah, hopper (no argument = all)
uv run render_videos.py LunarLander    # only runs whose folder name contains this text
```

Each run writes `exp/<env>_<exp_name>_sd<seed>_<time>/` with `log.csv`, `flags.json` and the final `agent.pt`. The plotting and rendering scripts read both `results/runs/` (the runs shown above) and `exp/`, and use the newest run for each seed. wandb runs in offline mode, so no account is needed; set `WANDB_MODE=online` to upload. On a headless Linux machine, MuJoCo rendering uses EGL (set automatically by `render_videos.py`).

Every run used one seed except LunarLander (three per variant). On a laptop with an RTX 4060, with several runs sharing the machine, CartPole took 6 minutes for 100K steps, LunarLander about 2 hours per seed, MsPacman about 3 hours for 1M steps (it is the one run where the GPU matters), and Hopper and HalfCheetah 8 to 9 hours each for 500K steps.

## References
- V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015. [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236)
- H. van Hasselt, A. Guez, D. Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016. [arXiv:1509.06461](https://arxiv.org/abs/1509.06461)
- S. Fujimoto, H. van Hoof, D. Meger, *Addressing Function Approximation Error in Actor-Critic Methods*, ICML 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine, *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*, ICML 2018. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- T. Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, 2018. [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)

## Credits

This project is inspired by **CS 285: Deep Reinforcement Learning** at UC Berkeley ([course website](https://rail.eecs.berkeley.edu/deeprlcourse/)).
