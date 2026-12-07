"""学習した方策を sim（既定）または実機で動かす。

sim:  python scripts/deploy.py --target 0.45 -0.20 0.15
実機: python scripts/deploy.py --target 0.45 -0.20 0.15 --robot enp2s0   （引数はネットワークインターフェース名）
目標は骨盤座標（x 前, y 左, z 上。骨盤の原点）。実機は docs/deploy.md を読んでから。**実機は未検証。**
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stable_baselines3 import SAC

from g1_reach.deploy import REAL_ACTION_SCALE, SimBackend, UnitreeBackend, run
from g1_reach.env import G1ReachEnv

ap = argparse.ArgumentParser()
ap.add_argument("--xml", default="models/unitree-g1-mujoco/assets/scene_33dof.xml")
ap.add_argument("--model", default="pretrained/reach")
ap.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"), help="骨盤座標の目標 (m)")
ap.add_argument("--scale", type=float, default=REAL_ACTION_SCALE, help="1 ステップの最大の動き (rad)")
ap.add_argument("--max-steps", type=int, default=300)
ap.add_argument("--robot", metavar="IFACE", help="実機のネットワークインターフェース名。無ければ sim")
args = ap.parse_args()

env = G1ReachEnv(args.xml)
model = SAC.load(args.model, env=env, device="cpu")
if args.robot:
    print("実機で右腕を動かす。確認: 1) ロボットが自立している 2) 周囲に人・物が無い 3) 非常停止を手元に置いた")
    if input("すべて満たしていれば yes と入力: ").strip() != "yes":
        sys.exit("中止")
    backend = UnitreeBackend(args.robot)
else:
    backend = SimBackend(env)
result = run(backend, model, env, args.target, args.max_steps, args.scale, real=bool(args.robot))
print(result)
sys.exit(0 if result["status"] == "reached" else 1)
