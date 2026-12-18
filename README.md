# NFTR

**NFTR: From Provable Mode-Averaging to Geodesic Subgoal Selection in Offline Goal-Conditioned RL**  
**ICLR 2027** · [Paper on arXiv](https://arxiv.org/abs/2607.07855) · [Publication page](https://erdemtbao.github.io/publication/2026-nftr)

Erdemt Bao<sup>*</sup>, Xing Lei<sup>*†</sup>, Jun Chen, Xuetao Zhang, Donglin Wang  
<sup>*</sup> Equal contribution · <sup>†</sup> Corresponding author

NFTR learns a hierarchical policy from previously collected trajectories. Imagine two routes around a wall. A policy that averages their intermediate destinations can point directly into the wall. NFTR models multiple possible subgoals and uses learned distances to favor those that make progress along a short route to the goal.

[Quick start](#quick-start) · [Training](#training) · [How NFTR works](#how-nftr-works) · [Evaluation and checkpoints](#evaluation-and-checkpoints) · [Citation](#citation)

## Quick start

Clone the repository and create a clean environment. The commands below use a Linux shell and Python 3.12.

```bash
git clone https://github.com/erdemtbao/NFTR.git
cd NFTR
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose **one** installation option from the repository root. Both use the bundled [OGBench](./ogbench) package.

### CPU setup for a short run

```bash
python -m pip install -e . \
  'jax[cpu]==0.4.38' 'flax==0.10.2' 'optax==0.2.4' 'chex==0.1.89' \
  'orbax-checkpoint==0.11.5' 'distrax==0.1.5' 'tensorflow-probability==0.25.0' \
  'numpy==1.26.4' 'gymnasium[mujoco]==1.1.1' 'mujoco==3.3.2' 'dm_control==1.0.30' \
  'wandb==0.19.11' ml_collections matplotlib moviepy pillow tqdm
```

### NVIDIA GPU setup

The training extra in [pyproject.toml](./pyproject.toml) requests JAX with CUDA 12 support. Use a compatible NVIDIA driver. This option leaves dependency versions open.

```bash
python -m pip install -e '.[train]' tqdm pillow
python -c "import jax; print(jax.devices())"
```

### Run one update and one evaluation episode

Run the following commands from the repository root after installation. The first run downloads the PointMaze training and validation files to `~/.ogbench/data/`. JAX compiles the model on the first update.

```bash
cd impls
python main.py \
  --agent=agents/nftr.py \
  --env_name=pointmaze-teleport-stitch-v0 \
  --seed=0 --run_group=smoke \
  --train_steps=1 --agent.batch_size=32 \
  --log_interval=1 --save_interval=1 \
  --eval_tasks=1 --eval_episodes=1 --video_episodes=0
```

Check `exp/OGBench/smoke/` for a new run directory containing `flags.json`, `train.csv`, `eval.csv`, and `params_1.pkl`. This checks the training and evaluation pipeline. A single episode cannot measure policy quality.

> Always pass `--agent=agents/nftr.py` to select NFTR. The shared training entry point defaults to GCIQL.

## Training

Run both examples from `impls/`. They preserve the two experiment settings provided with the implementation. Each uses one seed and 50 evaluation episodes per task. For headless runs without video, append `--video_episodes=0`.

### AntMaze Teleport — Navigate

```bash
python main.py --agent=agents/nftr.py \
  --env_name=antmaze-teleport-navigate-v0 \
  --run_group=nftr-antmaze --seed=0 --eval_episodes=50
```

### PointMaze Teleport — Stitch

```bash
python main.py --agent=agents/nftr.py \
  --env_name=pointmaze-teleport-stitch-v0 \
  --run_group=nftr-pointmaze --seed=0 --eval_episodes=50 \
  --agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 \
  --agent.rwdr_kappa=0.0
```

The PointMaze example samples actor goals equally from random states and future states on the same trajectory. It disables the triangle-slack penalty while retaining the flow policy and distance loss. To isolate the penalty's effect, repeat the same run with `--agent.rwdr_kappa=1.0` and a different run group. Keep the goal mixture and seeds fixed.

## How NFTR works

1. **Sample subgoals.** [HGCDataset](./impls/utils/datasets.py) selects a state, a goal, and an intermediate target from offline trajectories.
2. **Learn two scores.** A goal-conditioned value ensemble estimates progress. A metric residual network learns a directed distance using a contrastive objective and a one-step margin penalty.
3. **Fit the high-level policy.** A conditional RealNVP flow learns a distribution over latent subgoals. Targets with higher value improvement and less excess path length receive greater weight.
4. **Select actions.** At inference, the inverse flow maps Gaussian noise to a subgoal representation conditioned on the current state and goal. The low-level policy acts on the normalized representation.

For a state $s$, candidate $w$, and goal $g$, the high-level loss uses the following log weight before clipping and normalization:

$$
\log \omega = \alpha [V(w,g)-V(s,g)] - \kappa \, \min\{c, [d(s,w)+d(w,g)-d(s,g)]_+\}.
$$

The second term penalizes a detour through $w$. The implementation stops gradients through both scores during policy fitting. See [the NFTR agent](./impls/agents/nftr.py) and [network definitions](./impls/utils/networks.py).

| Agent option | Default | Purpose |
| --- | ---: | --- |
| `--agent.subgoal_steps` | 25 | Lookahead for trajectory targets |
| `--agent.rep_dim` | 10 | Dimension of the subgoal representation |
| `--agent.high_nf_num_blocks` | 4 | Number of flow coupling blocks |
| `--agent.high_alpha` | 3.0 | Weight on value improvement |
| `--agent.rwdr_kappa` | 1.0 | Strength of the detour penalty |
| `--agent.rwdr_slack_clip` | 10.0 | Upper bound on slack. A nonpositive value disables clipping. |
| `--agent.batch_size` | 1024 | Transitions per update |

## Evaluation and checkpoints

[The training loop](./impls/main.py) runs 1,000,000 updates by default. It evaluates after the first update and every 100,000 updates thereafter. The default is 20 episodes per task. Video episodes are excluded from the success statistics. The default evaluation temperature is zero for the low-level actor, while the flow still samples high-level noise.

| Output in `<save_dir>/OGBench/<run_group>/<run_name>/` | Contents |
| --- | --- |
| `flags.json` | Resolved run and agent configuration |
| `train.csv` | Training, validation, and timing metrics every 5,000 updates by default |
| `eval.csv` | Per-task success and `evaluation/overall_success`, the mean over evaluated tasks |
| `params_<step>.pkl` | Agent state saved every `--save_interval` updates, by default every 1,000,000 |

The default save directory is `exp/` relative to the working directory. [Weights & Biases logging](./impls/utils/log_utils.py) runs offline by default in a temporary directory. Keep the CSV files and configuration with your results.

To continue from a trusted checkpoint, repeat the training command with matching model settings and add `--restore_path=/path/to/run_directory --restore_epoch=1000000` for `params_1000000.pkl`. The path must match exactly one directory. A new run starts its logging counter at step 1. Only load checkpoints you trust because the loader uses Python pickle.

## Repository guide

| Path | Contents |
| --- | --- |
| [impls/agents/nftr.py](./impls/agents/nftr.py) | NFTR losses, updates, sampling, and default configuration |
| [impls/utils/](./impls/utils/) | Dataset sampling, network modules, evaluation, and logging |
| [impls/hyperparameters.sh](./impls/hyperparameters.sh) | OGBench baseline commands |
| [ogbench/](./ogbench/) | Benchmark environments, assets, and dataset loaders |
| [data_gen_scripts/](./data_gen_scripts/) | Optional data generation tools. Pre-collected datasets download automatically. |

## Citation

If you use NFTR in your research, please cite the paper.

```bibtex
@inproceedings{bao2027nftr,
  title     = {{NFTR}: From Provable Mode-Averaging to Geodesic Subgoal Selection in Offline Goal-Conditioned {RL}},
  author    = {Bao, Erdemt and Lei, Xing and Chen, Jun and Zhang, Xuetao and Wang, Donglin},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2607.07855}
}
```

## Acknowledgments and licensing

This implementation builds on [OGBench](https://github.com/seohongpark/ogbench). See the [upstream documentation](./OGBENCH_README.md) for benchmark details and citation information. The bundled OGBench code retains its [MIT license](./LICENSE). The [UR5e](./ogbench/manipspace/descriptions/universal_robots_ur5e/LICENSE) and [Robotiq 2F-85](./ogbench/manipspace/descriptions/robotiq_2f85/LICENSE) models retain their respective licenses.
