# NFTR: Training Commands for Ogbench Environments

The OGBench components in this repository are derived from a third-party project; the names credited in those components refer to the upstream project, not to the authors of this submission.

Example:

Run all commands from the `impls` directory:

# AntMaze Teleport Navigate
python main.py --seed=0 --env_name=antmaze-teleport-navigate-v0 --eval_episodes=50 --agent=agents/nftr.py

# PointMaze Teleport Stitch
python main.py --seed=0 --env_name=pointmaze-teleport-stitch-v0 --eval_episodes=50 --agent=agents/nftr.py --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.rwdr_kappa=0.0
