#!/usr/bin/env bash
# All remaining SAC experiments, 5 runs IN PARALLEL, then plots and GIFs.
#   InvertedPendulum, learned α          50K steps
#   HalfCheetah, α = 0.1                 500K steps
#   HalfCheetah, learned α               500K steps
#   Hopper, single Q (mean)              500K steps
#   Hopper, clipped double Q (min)       500K steps
# Long runs evaluate every 10K steps on 5 episodes (instead of every 5K on 10): evaluation
# would otherwise cost as many env steps as training itself.
# Progress:  tail -c 200 exp/sac_*.log        (tqdm bar per run)
set -e
cd "$(dirname "$0")/.."      # always run from the repo root
mkdir -p exp
LONG="-ei 10000 -neval 5"

uv run src/dqn_sac/run_sac.py -cfg experiments/sac/sanity_invertedpendulum_autotune.yaml  > exp/sac_pendulum_autotune.log 2>&1 &
uv run src/dqn_sac/run_sac.py -cfg experiments/sac/halfcheetah.yaml          $LONG      > exp/sac_halfcheetah.log 2>&1 &
uv run src/dqn_sac/run_sac.py -cfg experiments/sac/halfcheetah_autotune.yaml $LONG      > exp/sac_halfcheetah_autotune.log 2>&1 &
uv run src/dqn_sac/run_sac.py -cfg experiments/sac/hopper_singleq.yaml       $LONG      > exp/sac_hopper_singleq.log 2>&1 &
uv run src/dqn_sac/run_sac.py -cfg experiments/sac/hopper_clipq.yaml         $LONG      > exp/sac_hopper_clipq.log 2>&1 &

wait   # block until all five finish
echo "SAC runs done, making plots and GIFs"
uv run plot_results.py
uv run render_videos.py
echo "All done"
