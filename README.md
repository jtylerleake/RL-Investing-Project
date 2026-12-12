<div align="center">

# 📈 RL Investing Project

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-2ea44f)
![Data](https://img.shields.io/badge/data-50%20large--cap%20stocks-informational)

[Overview](#-overview) • [Installation](#%EF%B8%8F-installation) • [Quick start](#-quick-start) • [Experiments](#-experiments) • [Included results](#-included-results) • [Configuration](#%EF%B8%8F-configuration)

</div>

---

A Proximal Policy Optimization (PPO) agent observes a short window of normalized daily price features and decides, each day, whether to hold a stock or sit in cash. The agent is trained and evaluated with walk-forward cross-validation and compared against buy-and-hold, MACD, and random baselines. This code accompanies a study of how PPO's training recipe, planning horizon, and environment design affect a deliberately simple trading task. The experiments from that study are included as ready-to-run configurations, but the framework is general: the stock universe, features, reward, protocol, and hyperparameters are all set in configuration files.

> [!NOTE]
> **🤖 AI usage disclosure.** This repository was developed with the help of AI coding agents. Agents helped write, refactor, and debug code across the data pipeline; trading environment; experiment and sweep framework; and reporting tools. All final decisions were the author's, and AI-assisted changes were reviewed by the author.


## 🗂️ Repository layout

```
main.py                     command-line entry point
src/
  pipeline/                 data download and caching, features, trading environment
  models/                   PPO agent wrapper and rule-based baselines
  experiments/              cross-validation protocol, sweeps, evaluation, tracking
  reporting/                figures and tables from run outputs
  utils/                    configuration loading, metrics, logging, seeding
experiments/
  Large-Cap/config.py       base experiment configuration
  Large-Cap/report/         included result summaries
  Large-Cap/sweeps/         included sweep summaries and Experiment 3 checkpoints
  sweeps/                   sweep and final-run definitions
dataset/                    cached daily data for the 50 stocks
```

## 🔎 Overview

- **Environment.** Each episode follows one stock. The state is the last 14 trading days of 8 standardized features, plus the current position (cash or stock) and, optionally, the portfolio's current drawdown. The action is the position for the next day: all cash or fully invested.
- **Reward.** Daily log return of the portfolio, either absolute or in excess of buy-and-hold. Two optional terms make the task sequential: a proportional transaction fee on each change of position, and a penalty on new drawdown.
- **Agent.** PPO from Stable-Baselines3 with separate MLP policy and value networks. Training runs on CPU, with all training stocks of a fold stepped in parallel as one vectorized environment.
- **Evaluation.** Stocks are split into 3 folds, each with its own held-out test stocks and a set of validation stocks. Each fold is trained and tested on 3 walk-forward windows (10 years of training, the following 2 years of testing), with 3 seeds per cell. A checkpoint is saved after every PPO update, and the best one on the validation stocks is evaluated on test data.
- **Baselines.** Buy-and-hold, a MACD crossover rule (12/26/9), and a daily coin flip, all run in the same environment and paying the same fees.
- **Metrics.** Cumulative log return, annualized return, Sharpe ratio (2% annual risk-free rate), and maximum drawdown, plus trading behavior (time invested, turnover).

## ⚙️ Installation

Requires Python 3.10 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The included `dataset/` folder holds daily OHLCV data for 50 large-cap U.S. stocks (2005–2024), so no download is needed to reproduce the experiments. For other tickers or dates, data is fetched from Yahoo Finance (`yfinance`) and cached in `dataset/`.

## 🚀 Quick start

Run every command from the repository root.

```bash
python main.py validate                      # check the experiment config
python main.py sweep --list                  # list the sweeps and their status
python main.py run Large-Cap --workers auto  # full 3x3x3 protocol with the base config
```

`--workers auto` runs one cell per physical CPU core. At the default budget (1.3M environment steps), one training takes roughly 10–15 minutes on a single core.

## 🧰 Commands

| Command | What it does |
|---|---|
| `python main.py run <experiment>` | Train, then select checkpoints and evaluate (`train` and `infer` run each phase alone) |
| `python main.py sweep <name>` | Run a hyperparameter sweep from `experiments/sweeps/` on the screening split |
| `python main.py sweep --list` | List the sweeps, their status, and their winners |
| `python main.py final [final\|final3]` | Run a sweep's winning recipe with the full protocol on test data |
| `python main.py status [stage]` | Show training and inference progress |
| `python main.py report <what>` | Build figures and tables (`training`, `calibration`, `horizon`, `final`) from run outputs |
| `python main.py figures <experiment>` | Plot test-period portfolio paths and export LaTeX tables |
| `python main.py validate [experiment]` | Check configuration files |

Add `--help` to any command for its options. The training commands accept `--workers`.

## 🧪 Experiments

Sweeps run on a **screening split**: fold 1, window 1, scored on the validation stocks. Each sweep starts from the previous sweep's winner (recorded in its `best.json`), so they run in order:

| Sweep | Varies | Question |
|---|---|---|
| `exp1a_arch_lr` | Network size x learning rate | Do default settings leave performance on the table? |
| `exp1b_lr_nsteps` | Learning rate x rollout length | (Continues the calibration) |
| `exp2_horizon` | Discount factor x GAE lambda x episode length | Do longer planning horizons help? |
| `exp3_sequential` | Discount factor x drawdown penalty, with a 0.1% fee and later-year validation | Does planning ahead pay once actions have lasting consequences? |

```bash
python main.py sweep exp1a_arch_lr --workers auto
python main.py sweep exp1b_lr_nsteps --workers auto
python main.py sweep exp2_horizon --workers auto
python main.py sweep exp3_sequential --workers auto
python main.py final final3 --workers auto   # Experiment 3's winner: 27 runs on test data
```

`python main.py final` runs Experiment 2's winner instead.



---

## 📦 Included results

The repository includes the outputs needed to inspect the study without rerunning it:

- `experiments/Large-Cap/report/`: summary tables (CSV) and figures for each experiment and the final tests.
- `experiments/Large-Cap/sweeps/<sweep>/sweep_summary.csv` and `best.json`: every configuration's scores and each sweep's winner.
- `experiments/Large-Cap/sweeps/exp3_sequential/<config>/numeric_models/`: for each of the 18 Experiment 3 runs, the final checkpoint and the best-validation checkpoint. The best one is the row marked `selected` in the run's `analysis/.../checkpoint_curve.csv`.

Raw training logs and the remaining checkpoints are not included, so `python main.py status` reports the stages as untrained and `python main.py report` needs fresh runs. A checkpoint loads directly with Stable-Baselines3:

```python
from stable_baselines3 import PPO

model = PPO.load(
    "experiments/Large-Cap/sweeps/exp3_sequential/gamma-0_penalty-2/"
    "numeric_models/seed_0/fold_1_window_1_checkpoints/checkpoint_1310400_steps.zip",
    device="cpu",
)
```

Rerunning a sweep writes into the same folders. `--restart` deletes a sweep's outputs, including the included checkpoints.

## 🛠️ Configuration

An experiment is a folder in `experiments/` with a `config.py` that defines `EXPERIMENT_CONFIG`. `experiments/Large-Cap/config.py` documents its settings; the main groups are:

- **Data:** tickers, date range, features, observation window, feature scaling.
- **Environment:** allocation levels, reward (`'log return'` or `'excess log return'`), training episode length, and the optional `Transaction cost`, `Drawdown penalty`, and `Observe drawdown` (see `experiments/sweeps/exp3_sequential.py`).
- **Protocol:** number of folds, validation stock ratio, training and evaluation years, number of walk-forward windows, training seeds, and the optional `Validation period: 'late'`, which validates on the last years of each training period.
- **PPO:** network architecture, learning rate, rollout steps, batch size, epochs, discount factor, GAE lambda, clip range, entropy and value coefficients, total timesteps.

To create a new experiment, copy `experiments/Large-Cap/` to a new folder, edit its `config.py`, and run `python main.py validate <name>`. To define a new sweep, add a file to `experiments/sweeps/` with a `SWEEP` dict (a base experiment, fixed settings, and a grid of variants); the existing sweeps show the format.
