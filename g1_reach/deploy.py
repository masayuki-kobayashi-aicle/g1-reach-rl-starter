"""学習した到達の方策を、sim または実機（Unitree SDK の arm_sdk）で動かす。

実機は右腕 7 関節だけを動かす。脚と立位はロボット本体の制御に任せる（腰は動かさず、左腕・腰 yaw は開始時の角度を保つ）。
同じ制御ループを SimBackend（MuJoCo）と UnitreeBackend（実機）で共有する。まず SimBackend で通すこと。

**実機は検証していない**（docs/deploy.md）。安全の仕組み（低速、可動域、追従誤差で停止、重みの段階的な増減）は入れてあるが、
それで十分とは言えない。人が離れた所で、非常停止を手元に置いて使う。
"""
import time

import mujoco
import numpy as np

from g1_reach.env import CTRL_DT_STEPS, PELVIS_Z, REACH_EPS, G1ReachEnv

CONTROL_DT = 0.02          # 50 Hz（学習時の 1 ステップ = 20 ms と同じ）
REAL_ACTION_SCALE = 0.015  # rad/step（約 0.75 rad/s）。学習時は 0.15。sim では 0.01〜0.03 で到達を確認
MAX_TRACKING_ERROR = 0.35  # 指令と実測の差がこれを超えたら止める（rad）
RANGE_MARGIN = 0.05        # 可動域の端から離す（rad）
HOME_SECONDS = 3.0         # 開始姿勢（腕を下ろした 0 姿勢）へ動かす時間
START_TOLERANCE = 0.30     # 開始時にこれ以上 0 姿勢から離れていたら実行しない（rad）
KP_REAL, KD_REAL = 60.0, 1.5  # Unitree 公式サンプルと同じ
ARM_SDK_TOPIC, LOWSTATE_TOPIC = "rt/arm_sdk", "rt/lowstate"
WEIGHT_INDEX = 29          # motor_cmd[29].q が arm_sdk の重み（1 で有効）
RIGHT_ARM = list(range(22, 29))
HOLD_JOINTS = list(range(15, 22)) + [12]  # 左腕 7 + 腰 yaw: 開始時の角度を保つ
WEIGHT_SECONDS = 2.0


class Kinematics:
    """腕の角度から手先位置を求める（MuJoCo の順運動学）。骨盤座標 → sim の world は z に PELVIS_Z を足す。"""

    def __init__(self, env: G1ReachEnv):
        self.env = env

    def ee_world(self, q_arm):
        e = self.env
        mujoco.mj_resetData(e.m, e.d)
        e.d.qpos[e.q_adr] = e.q_hold
        e.d.qpos[e.q_adr[e.arm_idx]] = q_arm
        mujoco.mj_forward(e.m, e.d)
        return e.ee()


class SimBackend:
    """MuJoCo。デプロイの制御ループを、実機なしで通すために使う。"""

    def __init__(self, env: G1ReachEnv):
        self.env = env
        env._reset_pose(); env._settle(np.zeros(7))

    def read(self):
        e = self.env
        return e.d.qpos[e.q_adr[e.arm_idx]].copy(), e.d.qvel[e.v_adr[e.arm_idx]].copy()

    def command(self, q_target):
        e = self.env
        e.q_hold[e.arm_idx] = q_target
        for _ in range(CTRL_DT_STEPS):
            e._pd(e.q_hold); mujoco.mj_step(e.m, e.d)

    def close(self):
        pass


class UnitreeBackend:
    """実機（G1 29DoF）。unitree_sdk2_python の arm_sdk で右腕だけ動かす。"""

    def __init__(self, iface: str):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, iface)
        self.pub = ChannelPublisher(ARM_SDK_TOPIC, LowCmd_); self.pub.Init()
        self.sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_); self.sub.Init(self._on_state, 10)
        self.cmd, self.crc, self.state, self.weight = unitree_hg_msg_dds__LowCmd_(), CRC(), None, 0.0
        t0 = time.time()
        while self.state is None:
            if time.time() - t0 > 10: raise RuntimeError("rt/lowstate が来ない。ネットワークと iface を確認する")
            time.sleep(0.1)
        self.hold = {j: self.state.motor_state[j].q for j in HOLD_JOINTS}

    def _on_state(self, msg):
        self.state = msg

    def read(self):
        ms = self.state.motor_state
        return (np.array([ms[j].q for j in RIGHT_ARM]), np.array([ms[j].dq for j in RIGHT_ARM]))

    def command(self, q_target):
        targets = {**self.hold, **dict(zip(RIGHT_ARM, q_target))}
        self.cmd.motor_cmd[WEIGHT_INDEX].q = float(self.weight)
        for j, q in targets.items():
            m = self.cmd.motor_cmd[j]
            m.tau, m.q, m.dq, m.kp, m.kd = 0.0, float(q), 0.0, KP_REAL, KD_REAL
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def ramp_weight(self, to: float, current_q):
        """重みを段階的に変える（0 → 1: arm_sdk を有効に、1 → 0: ロボットの制御へ戻す）。"""
        n = int(WEIGHT_SECONDS / CONTROL_DT); w0 = self.weight
        for i in range(1, n + 1):
            self.weight = w0 + (to - w0) * i / n
            self.command(current_q); time.sleep(CONTROL_DT)

    def close(self):
        pass


def move_to(backend, q_from, q_to, seconds, sleep):
    for i in range(1, int(seconds / CONTROL_DT) + 1):
        backend.command(q_from + (q_to - q_from) * i * CONTROL_DT / seconds)
        if sleep: time.sleep(CONTROL_DT)


def run(backend, model, env: G1ReachEnv, target_pelvis, max_steps=300, action_scale=REAL_ACTION_SCALE, real=False):
    """方策のループ。target_pelvis は骨盤座標の目標 (x, y, z)。結果の dict を返す。"""
    kin, target = Kinematics(env), np.asarray(target_pelvis, float) + [0, 0, PELVIS_Z]
    lo, hi = env.arm_range[:, 0] + RANGE_MARGIN, env.arm_range[:, 1] - RANGE_MARGIN
    q, _ = backend.read()
    if np.abs(q).max() > START_TOLERANCE:
        raise RuntimeError(f"開始姿勢が 0 姿勢から離れている（最大 {np.abs(q).max():.2f} rad）。腕を下ろしてから実行する")
    if real: backend.ramp_weight(1.0, q)
    cmd, hit_at, last_d, status = q.copy(), None, None, "timeout"
    for t in range(max_steps):
        q, qd = backend.read()
        if np.abs(q - cmd).max() > MAX_TRACKING_ERROR:
            status = f"stopped: tracking error {np.abs(q - cmd).max():.2f} rad"; break
        ee = kin.ee_world(q); last_d = float(np.linalg.norm(target - ee))
        if last_d <= REACH_EPS:
            hit_at, status = t, "reached"; break
        obs = {"observation": np.concatenate([q, qd * 0.1, ee]).astype(np.float32)[None],
               "achieved_goal": ee.astype(np.float32)[None], "desired_goal": target.astype(np.float32)[None]}
        a = np.clip(model.predict(obs, deterministic=True)[0][0], -1, 1)
        cmd = np.clip(cmd + action_scale * a, lo, hi)
        backend.command(cmd)
        if real: time.sleep(CONTROL_DT)
    q, _ = backend.read()
    if real: backend.ramp_weight(0.0, q)  # 最後は必ずロボット本体の制御へ戻す
    return {"status": status, "steps": t + 1, "final_dist_m": last_d, "reached_at": hit_at}
