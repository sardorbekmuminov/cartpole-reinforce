# CartPole REINFORCE

A policy-gradient agent (REINFORCE, PyTorch) that learns to balance a pole in Gymnasium's `CartPole-v1`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sardorbekmuminov/cartpole-reinforce/blob/main/cartpole_reinforce.ipynb)

![Trained agent](assets/agent.gif)

## Method
- Policy network: `4 → 64 → ReLU → 2 → Softmax` (450 parameters)
- Discounted returns (γ = 0.99), normalised per episode
- Loss: `-Σ log π(a|s) · G`, Adam optimizer, 500 episodes

## Results
![Learning curves](assets/learning_curves.png)

Average episode length (maximum 500):

| lr | seed | last 50 training episodes | greedy test (50 episodes) |
|---|---|---|---|
| 0.002 | 0 | 452.7 | 491.3 |
| 0.002 | 1 | 482.0 | 500.0 |
| 0.002 | 42 | 384.9 | 500.0 |
| 0.01 | 0 | 500.0 | 500.0 |
| 0.01 | 1 | 500.0 | 500.0 |
| 0.01 | 42 | 9.5 | 9.4 |

Baselines (100 episodes): random 23.9, pole-angle rule 42.8, angle + angular velocity rule 483.7.

**Takeaway:** `lr=0.01` can learn faster but collapsed on one of three seeds, so a single run is not enough to judge a setting. Exact numbers may differ between library versions.

## Run it
Use the Colab badge above, or locally:

```bash
pip install -r requirements.txt
python train.py --lr 0.002 --seed 42
```

## Structure
```
cartpole_reinforce.ipynb   experiments with outputs
train.py                   command-line training
models/policy.pt           trained weights (lr=0.002, seed=42)
assets/                    plot and animation
```

## Possible next steps
Baseline (value network), Actor-Critic, PPO.

## Acknowledgement
Started from a Reinforcement Learning lesson at Najot Ta'lim; extended with multi-seed experiments and evaluation.
