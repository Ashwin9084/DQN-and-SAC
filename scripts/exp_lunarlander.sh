#!/usr/bin/env bash
# LunarLander: vanilla DQN vs Double DQN, 3 seeds each. 6 runs IN PARALLEL (500K steps each).
# Progress:  tail -c 200 exp/lunar_*.log      (tqdm bar, out of 500000)
set -e
cd "$(dirname "$0")/.."      # always run from the repo root
mkdir -p exp

for seed in 1 2 3; do
  uv run src/dqn_sac/run_dqn.py -cfg experiments/dqn/lunarlander_vanilla.yaml --seed $seed > exp/lunar_vanilla_sd$seed.log 2>&1 &
  uv run src/dqn_sac/run_dqn.py -cfg experiments/dqn/lunarlander.yaml         --seed $seed > exp/lunar_double_sd$seed.log  2>&1 &
done

wait   # block until all six finish
echo "LunarLander DQN done"
