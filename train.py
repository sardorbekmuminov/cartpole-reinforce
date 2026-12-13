"""Train a REINFORCE agent from the command line: python train.py --lr 0.002"""
import argparse
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def make_policy():
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(),
                         nn.Linear(64, 2), nn.Softmax(dim=-1))


def discounted_returns(rewards, gamma):
    G, result = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        result.append(G)
    return result[::-1]


def train(episodes, lr, gamma, seed):
    torch.manual_seed(seed)
    policy = make_policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    lengths = []
    for ep in range(episodes):
        s, _ = env.reset()
        log_probs, rewards, done = [], [], False
        while not done:
            dist = Categorical(policy(torch.tensor(s)))
            a = dist.sample()
            log_probs.append(dist.log_prob(a))
            s, r, term, trunc, _ = env.step(a.item())
            rewards.append(r)
            done = term or trunc
        G = torch.tensor(discounted_returns(rewards, gamma))
        G = (G - G.mean()) / (G.std() + 1e-8)
        loss = -(torch.stack(log_probs) * G).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lengths.append(len(rewards))
        if (ep + 1) % 50 == 0:
            print(f"episode {ep + 1:4d} | average of last 50: {np.mean(lengths[-50:]):.1f}")
    env.close()
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    policy = train(args.episodes, args.lr, args.gamma, args.seed)
    os.makedirs("models", exist_ok=True)
    torch.save(policy.state_dict(), "models/policy.pt")
    print("Saved to models/policy.pt")
