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
ap.add_argument("--check-only", action="store_true", help="実機: 起動前の確認だけして終わる（何も送らない）")
ap.add_argument("--robot", metavar="IFACE", help="実機のネットワークインターフェース名。無ければ sim")
args = ap.parse_args()

env = G1ReachEnv(args.xml)
model = SAC.load(args.model, env=env, device="cpu")
CAUTION = """
==================== 注意（実機）====================
  この方策と、このデプロイのコードは、実機で動かして確認していない（sim のみ）。
  腕が机や体に当たる、腰が揺れる、通信が切れると重みが残る、などが起こりうる。
  最初は吊り下げ・低い目標・非常停止を手元に。詳細: docs/deploy.md
=====================================================
"""
if args.robot:
    print(CAUTION)
if args.robot and not args.check_only:
    print("実機で右腕を動かす。確認: 1) ロボットが自立している 2) 周囲に人・物が無い 3) 非常停止を手元に置いた")
    if input("すべて満たしていれば yes と入力: ").strip() != "yes":
        sys.exit("中止")
    backend = UnitreeBackend(args.robot)
elif args.robot:
    backend = UnitreeBackend(args.robot)
    if args.check_only:
        problems = backend.preflight()
        print("OK（何も送っていない）" if not problems else "外れた: " + " / ".join(problems))
        sys.exit(1 if problems else 0)
else:
    backend = SimBackend(env)
result = run(backend, model, env, args.target, args.max_steps, args.scale, real=bool(args.robot))
print(result)
sys.exit(0 if result["status"] == "reached" else 1)
