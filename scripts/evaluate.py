"""学習した方策を数値で評価する（目視に頼らない）。

使い方: python scripts/evaluate.py [--model runs/reach] [--episodes 30]
測るもの: 成功数 / 到達後に離れた数 / 手先の直線度 / 腕のめり込み(mm) / 脚・腰の保持ずれ(rad)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import SAC

from g1_reach.env import REACH_EPS, G1ReachEnv

ap = argparse.ArgumentParser()
ap.add_argument("--xml", default="models/unitree-g1-mujoco/assets/scene_33dof.xml")
ap.add_argument("--model", default="pretrained/reach")
ap.add_argument("--episodes", type=int, default=30)
ap.add_argument("--random", action="store_true", help="学習せずランダム行動（比較用）")
args = ap.parse_args()

env = G1ReachEnv(args.xml)
model = None if args.random else SAC.load(args.model, env=env, device="cpu")
rows = []
for ep in range(args.episodes):
    o, _ = env.reset(seed=5000 + ep)
    p0, prev, path, first, dists, pen, dev = env.ee(), env.ee(), 0.0, None, [], 0.0, 0.0
    for t in range(env.max_steps):
        a = env.action_space.sample() if model is None else model.predict(o, deterministic=True)[0]
        o, r, te, tr, info = env.step(a)
        e = env.ee(); path += np.linalg.norm(e - prev); prev = e
        d = float(np.linalg.norm(env.target - e)); dists.append(d)
        if first is None and d <= REACH_EPS:
            first = t
        for c in env.d.contact[:env.d.ncon]:
            b1, b2 = env.m.geom_bodyid[c.geom1], env.m.geom_bodyid[c.geom2]
            if (b1 in env.arm_body_ids) != (b2 in env.arm_body_ids) and c.dist < 0:
                pen = max(pen, -c.dist)
        dev = max(dev, np.abs(env.d.qpos[env.q_adr[:15]] - env.q_hold[:15]).max())
    after = max(dists[first:]) if first is not None else np.nan
    rows.append((info["is_success"], first is not None, after, np.linalg.norm(env.target - p0) / max(path, 1e-9), pen, dev))
R = np.array(rows, dtype=float); n = args.episodes; reached = R[:, 1] == 1
print(f"成功（最後に 3 cm 以内）: {int(R[:, 0].sum())}/{n}")
print(f"途中で一度でも 3 cm 以内: {int(reached.sum())}/{n}")
print(f"到達後に 3 cm を超えて離れた: {int((R[reached, 2] > REACH_EPS).sum())}/{int(reached.sum())}")
print(f"手先の直線度（1 = 一直線）: 中央値 {np.median(R[:, 3]):.2f}")
print(f"腕の最大めり込み: {R[:, 4].max() * 1000:.1f} mm")
print(f"脚・腰の最大ずれ: {R[:, 5].max():.3f} rad")
