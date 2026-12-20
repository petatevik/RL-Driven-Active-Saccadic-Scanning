![RL-Driven Active Saccadic Scanning — conceptual cover illustration](figures/project_cover.png)

# RL-Driven Active Saccadic Scanning

**Visual sampling under simulated occipital visual field deficits**

**Author:** Tatevik Petrosyan (individual project) · American University of Armenia · DS232 / CS380 Reinforcement Learning · Fall 2026

A computational research project exploring how reinforcement learning agents can learn to direct visual attention when part of the visual field is masked. The project connects active perception, sequential decision-making and computational neuroscience, and is motivated by the longer-term Artificial Occipital Lobe (AOL) research concept.

Motivated by **homonymous hemianopia**, a visual condition involving loss of the same half of the visual field in both eyes, this project investigates how reinforcement learning can support the development of compensatory saccadic scanning strategies in simulated environments.

The experiments use synthetic environments and MNIST images; they do not model individual patients or establish clinical efficacy.

**Technology stack:** Python · PyTorch · Torchvision · Gymnasium · NumPy · Matplotlib

## Overview

The project evaluates active visual sampling in three environments of increasing complexity.

### Experimental design

| Stage | Environment | Methods |
| --- | --- | --- |
| 1 — Discrete visual search | 8 × 8 gridworld, masked left hemifield, 3 × 3 virtual fovea, horizontal / vertical target | Q-learning, SARSA, stochastic Dyna-Q |
| 2 — Active image recognition | 28 × 28 MNIST digits 0–4, masked left hemifield, 8 × 8 foveal patches, spatial memory | Double CNN-DQN, CNN-PPO |
| 3 — Continuous attention control | 2D moving target, partial visibility, last-seen position and estimated velocity, 60-step episodes | Twin Delayed DDPG (TD3) |

## Approach

The agents interact with three custom Gymnasium environments. Discrete actions shift the virtual fovea or classify a target; continuous actions control a two-dimensional gaze displacement. Rewards balance task success, exploration and movement cost. In stage 3 the reward additionally balances tracking distance, foveal lock and action energy. The supplied implementations use a discount factor of 0.95.

### Stage 1 — Tabular control and planning

Compare model-free off-policy Q-learning, on-policy SARSA and stochastic Dyna-Q planning across 15 seeds and 600 training episodes per method. The benchmark Dyna-Q implementation samples empirical transition histories and performs 15 planning updates per real transition once its model is sufficiently populated.

### Stage 2 — Deep reinforcement learning

The observation consists of a revealed image, a spatial memory mask and a fovea map. Two convolutional architectures learn to choose gaze movements and digit classification actions.

- **Double CNN-DQN:** replay memory, epsilon-greedy exploration, separate target network, Double-DQN target and gradient clipping.
- **CNN-PPO:** actor–critic network, generalized advantage estimation, clipped policy objective, entropy regularization and minibatch updates.

### Stage 3 — Continuous tracking

The actor outputs a bounded two-dimensional displacement. Twin critics, clipped double-Q targets, target policy smoothing, delayed actor updates and Polyak averaging implement TD3. The environment supplies a fixed moving-target trajectory with intermittent visibility.

## Results

### Stage 1 — Tabular benchmark

| Algorithm | Final smoothed mean episode return |
|---|---:|
| Dyna-Q | **+8.25** |
| Q-learning | +7.34 |
| SARSA | +7.28 |

![Stage 1 tabular methods benchmark](figures/stage1_benchmark.webp)

Values are taken from the original benchmark plot (20-episode moving average of the across-seed mean); shading is ±0.3 times the smoothed across-seed standard deviation, not a confidence interval. The gridworld provides an abstract orientation hint after two target pixels have been located.

### Stage 2 — Deep RL benchmark

| Algorithm | Final training episode return (60-episode moving average) | Final training task accuracy (60-episode moving average) |
|---|---:|---:|
| CNN-DQN | **+4.80** | **66.7%** |
| CNN-PPO | +0.66 | 38.3% |

![Stage 2 comparison of training return and classification accuracy](figures/stage2_benchmark.webp)

The recorded runs use 1,500 training episodes per method at seed 0; the plot includes a nominal 20% uniform-class guessing baseline for five digits. Correct classification also requires sufficient blind-side exploration. Accuracy is training-task success, not held-out MNIST test accuracy. The reported differences describe these recorded experiments, not a multi-seed deep RL ranking.

### Stage 3 — Continuous tracking

A trained actor checkpoint and a demonstration video are included; no aggregate Stage 3 benchmark was supplied.

### Demonstrations

Open these original MP4 files (download if playback is unavailable on GitHub):

| Stage | Demonstration |
| --- | --- |
| 1 | [Dyna-Q](demos/stage1_dynaq_saccades.mp4) · [Q-learning](demos/stage1_qlearning_saccades.mp4) · [SARSA](demos/stage1_sarsa_saccades.mp4) |
| 2 | [CNN-DQN](demos/stage2_dqn_saccades.mp4) · [CNN-PPO](demos/stage2_ppo_saccades.mp4) |
| 3 | [TD3 continuous tracking](demos/stage3_td3_tracking.mp4) |

The video recorder uses separate tabular training settings and action-selection heuristics for illustrative scanpaths; Stage 2 also constrains actions in the demonstration. These videos are not independent quantitative policy evaluations.

## Getting started

Use Python 3.11 or 3.12 and install the dependencies. PyTorch and torchvision must be installed as a compatible pair (CPU or CUDA as appropriate). An internet connection is needed for the initial MNIST download.

```bash
git clone https://github.com/petatevik/RL-Driven-Active-Saccadic-Scanning.git
cd RL-Driven-Active-Saccadic-Scanning
python -m venv .venv
```

Activate the environment: Windows PowerShell `.\.venv\Scripts\Activate.ps1`; macOS/Linux `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Run any training stage separately from the repository root:

```bash
python stage1_tabular.py
python stage2_dqn_ppo.py
python stage3_td3.py
```

Full training may be computationally intensive; the original figures and model weights are already included. The scripts select CUDA when available for neural-network training. New plots and checkpoints are placed in the ignored `generated/` directory. MNIST is downloaded to the ignored `data/` directory.

To regenerate demonstration videos, run:

```bash
python record_demos.py
```

The recorder prefers the supplied state dictionaries in `models/` and otherwise trains or loads generated weights. It retrains the three tabular policies and writes six new videos in `generated/demos/`. Only load trusted checkpoints; the recorder uses PyTorch's weights-only loading. Stage 3 does not set a fixed training seed in the original implementation.

## Repository contents

```text
RL-Driven-Active-Saccadic-Scanning/
├── stage1_tabular.py         # Gridworld and tabular benchmark
├── stage2_dqn_ppo.py         # Masked MNIST and deep RL benchmark
├── stage3_td3.py             # Continuous tracking and TD3
├── record_demos.py           # Animation generation
├── models/                  # Three original PyTorch state dictionaries
├── figures/                 # Original benchmark plots and project cover
├── demos/                   # Six original demonstration videos
├── docs/                    # Individual project proposal
├── requirements.txt
└── .gitignore
```

### Project materials

- [Individual project proposal](docs/individual_project_proposal.pdf) — research motivation and planned methodology (the repository documents the implemented experiments).
- [Stage 1 source](stage1_tabular.py) · [Stage 2 source](stage2_dqn_ppo.py) · [Stage 3 source](stage3_td3.py)
- [Original trained model checkpoints](models/) · [Original benchmarks](figures/) · [Original demo videos](demos/)

## Notes

The original training methods and hyperparameters are retained. The public copy corrects the Stage 1 observation-space declaration to match the four-field tuple, separates generated outputs from original artifacts, enables Stage 3 checkpoint saving, and uses weights-only checkpoint loading. All four Python scripts passed syntax compilation; all six MP4s decoded without errors, and the three checkpoint archives passed CRC integrity checks. Dependencies were not available in the review environment, so new model training and checkpoint inference were not run. The figures, checkpoint bytes, videos and proposal are retained as supplied.
