"""SAC + HER で G1 右腕の到達を学習する（CPU で約 15 分）。

使い方: python scripts/train.py [--steps 60000] [--out runs/reach]
設定は rl-zoo の FetchReach と同じ（gamma 0.95, batch 2048, lr 1e-3, tau 0.05, net 64x64）。
既定設定の SAC では 3 万ステップで 0/30 だった（docs/pitfalls.md）。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import SAC, HerReplayBuffer

from g1_reach.env import G1ReachEnv

ap = argparse.ArgumentParser()
ap.add_argument("--xml", default="models/unitree-g1-mujoco/assets/scene_33dof.xml")
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--out", default="runs/reach")
args = ap.parse_args()

model = SAC(
    "MultiInputPolicy", G1ReachEnv(args.xml), replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
    learning_starts=1000, gamma=0.95, batch_size=2048, learning_rate=1e-3, tau=0.05,
    policy_kwargs=dict(net_arch=[64, 64]), seed=0, device="cpu", verbose=1)
model.learn(args.steps)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
model.save(args.out)
print("saved:", args.out + ".zip")
