# Usage Guide

## Online Version

The app also runs in the browser with nothing to install: **[try it live](https://www.gaudoin.com/bayesian-coin/)**. It is a static JavaScript port in `docs/` with the same maths (checked against the Python classes by `tests/check.html`). Differences from the Dash app:

- extra **Examples** and **Background** tabs: one-click scripted runs (e.g. 20 heads under three priors) and the story behind the project
- presets: the composed prior, Jeffreys only, and an informative Beta(1000, 1000)
- no Reset step: **Run steps** and **Replay flips** both use whatever prior is set. Run continues the current run, or after a prior change starts a new one; Replay re-runs all of the current run's flips, from the first, under the prior now set, so priors can be compared on identical evidence. Earlier runs stay as dotted mean lines in the statistics plot (up to 5) until **Clear**
- uncertainty band: 10–90% posterior interval (default) or mean ± 1 sd; the interval is asymmetric and can jump at point masses (see the Theory tab)
- one weights display toggle (log-weights or probabilities)
- the plots start at step 0, the prior itself; a dot marks the last point of each hypothesis before it is ruled out
- editing a prior setting shows a note that the next Run or Replay will use it; the hierarchy diagram always shows the model that is running
- at most 100,000 steps per run (runs accumulate, so longer histories are fine)
- long histories are thinned for plotting: every step up to 2,000, then about 5,000 points per line (ruled-out hypotheses and changes of the true p are always kept); tick "Plot every step" for full detail, which takes tens of seconds for a 200,000-step history
- zooming or panning one plot moves the other two, and the probability plots refit their y axis to the visible steps; double-click or autoscale shows the whole run with y fitted to the data; display toggles keep the current view

To run it locally: `python -m http.server` in the repo root, then open http://localhost:8000/docs/.

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:**
- numpy, pandas, scipy
- dash, plotly
- matplotlib, seaborn (for notebooks)

## Running the App

```bash
python app.py
```

Open http://localhost:8050 in your browser.

## App Features

### Tabs

**Simulation** - Interactive visualisation of Bayesian updating

**Theory** - Mathematical formulas and concepts

### Prior Configuration (Left Panel)

Configure the initial mixture weights for each hypothesis:

| Parameter | Description |
|-----------|-------------|
| P(always tails) | Weight for p=0 hypothesis (DeltaPrior) |
| P(always heads) | Weight for p=1 hypothesis (DeltaPrior) |
| P(fair coin) | Weight for p=0.5 hypothesis (DeltaPrior) |
| P(unknown bias) | Weight for Beta prior (continuous) |
| Beta α, β | Shape parameters for the Beta prior |

**Combine one-sided priors**: Groups p=0 and p=1 into a single "one-sided" sub-mixture.

### Simulation Controls

| Control | Description |
|---------|-------------|
| True coin probability | The actual probability used to generate flips |
| Number of steps | How many coin flips to simulate |
| Reset / Initialize | Create a new prior with current settings |
| Run Steps | Simulate N flips and update the posterior |

### Plots (Right Panel)

**Hypothesis Weights Over Time**: Shows how mixture weights evolve as evidence accumulates. Watch impossible hypotheses get ruled out.

**Posterior Statistics**: Mean and standard deviation of the posterior. Confidence band shows uncertainty.

**Observed Flips**: Cumulative mean of simulated flips vs true probability.

### Display Options

| Option | Description |
|--------|-------------|
| Log scale for weights | Show log-weights (useful when weights span many orders of magnitude) |
| Show as probabilities | Convert log-weights to probabilities (sums to 1) |

## Typical Experiments

### 1. Fair Coin Detection

```
P(fair) = 1000000, P(unknown) = 0.001, True prob = 0.5
```
Run 100+ steps. Fair coin hypothesis should dominate.

### 2. Biased Coin Detection

```
P(fair) = 1000000, P(unknown) = 0.001, True prob = 0.7
```
Run 100+ steps. Watch "Unknown (Beta)" take over as evidence accumulates.

### 3. One-Sided Coin

```
P(always heads) = 1, P(fair) = 1000000, True prob = 1.0
```
Run 10+ steps. "Always heads" should quickly dominate (no tails observed).

### 4. Ruling Out Impossible Hypotheses

```
P(always tails) = 1, P(always heads) = 1, P(fair) = 1, True prob = 0.5
```
Run 2-3 steps. Watch one-sided hypotheses get ruled out (weight → 0) after seeing both heads and tails.

### 5. The "Lucky Streak" Story (see [Background](README.md#background))

This experiment visualises why hierarchical priors match intuition:

**Step 1:** Reset with default weights (P(fair) = 10⁶), run 20 steps with True prob = 1.0 (all heads)
- 20 heads is ~1 in a million (2²⁰ ≈ 10⁶)—same order as the fair prior weight!
- Watch the weights start to shift: "Fair" loses ground, "One-sided" gains
- This is the moment of doubt: maybe this isn't a normal coin?

**Step 2:** Continue with 100 steps at True prob = 0.5 (fair coin)
- Seeing tails immediately rules out "Always heads" (weight → 0)
- "Fair" recovers and dominates again
- The hierarchical prior handled both the lucky streak and the return to normal

A pure Beta prior would have been permanently biased by those first 20 heads. The mixture "forgets" the streak once contradicting evidence arrives.

## Programmatic Usage

```python
from src.bayesian_coin import BetaPrior, DeltaPrior, CompoundPrior
from src.utils import mk_coin
import numpy as np

# Create a compound prior
coin = mk_coin(
    p_0=1,           # Weight for p=0
    p_1=1,           # Weight for p=1
    p_fair=1000000,  # Weight for p=0.5
    p_noninf=0.001,  # Weight for Beta prior
    combine=True,    # Combine one-sided priors
    beta_alpha=0.5,  # Jeffreys prior
    beta_beta=0.5
)

# Simulate evidence
flips = np.random.binomial(1, 0.7, size=100)  # Biased coin

# Update with evidence
coin.update(flips)

# Get posterior statistics
mean, std = coin.stats(std=True)
print(f"Posterior mean: {mean:.4f} +/- {std:.4f}")

# Get mixture weights
weights = np.exp(coin._params['logweights'])
print(f"Weights: {weights}")
```
