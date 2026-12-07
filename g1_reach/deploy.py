"""学習した到達の方策を、sim または実機（Unitree SDK の arm_sdk）で動かす。

実機: 純正の立位制御（ai など）で立たせたまま、`rt/arm_sdk` で腕 14 関節（15〜28）を借りる。右腕 7 関節は方策、左腕 7 関節は開始時の角度を保つ。
腰（12〜14）は、立位制御が `rt/lowcmd` に出している目標・kp・kd を読み取って同じ条件で支える（kp 60 では腕を前に出すと腰が折れた記録がある）。
脚には書かない。手は動かさない。作り方は、実機で確認済みの再生・テレオペと同じ（docs/deploy.md）。

同じ制御ループを SimBackend（MuJoCo）と UnitreeBackend（実機）で共有する。**この到達の方策を実機で動かしたことは無い。**
"""
import threading
import time

import mujoco
import numpy as np

from g1_reach.env import CTRL_DT_STEPS, PELVIS_Z, REACH_EPS, G1ReachEnv

CONTROL_DT = 0.02          # 50 Hz（学習時の 1 ステップ = 20 ms と同じ）
REAL_ACTION_SCALE = 0.015  # rad/step（約 0.75 rad/s）。学習時は 0.15。sim では 0.01〜0.03 で到達を確認
MAX_TRACKING_ERROR = 0.35  # 指令と実測の差がこれを超えたら止める（rad）
RANGE_MARGIN = 0.05        # 可動域の端から離す（rad）
START_TOLERANCE = 0.30     # 開始時にこれ以上 0 姿勢から離れていたら実行しない（rad）
KP_REAL, KD_REAL = 60.0, 1.5  # 腕。Unitree 公式サンプルと、実機で確認済みの再生と同じ
ARM_SDK_TOPIC, LOWSTATE_TOPIC, LOWCMD_TOPIC = "rt/arm_sdk", "rt/lowstate", "rt/lowcmd"
DDS_DOMAIN_ID = 0
WEIGHT_INDEX = 29          # motor_cmd[29].q が arm_sdk の重み（0 = 標準制御、1 = この指令）
LEG, WAIST = list(range(0, 12)), [12, 13, 14]
LEFT_ARM, RIGHT_ARM = list(range(15, 22)), list(range(22, 29))
ENGAGE_SECONDS, RELEASE_SECONDS, FAST_RELEASE_SECONDS = 2.0, 5.0, 1.5
STATE_MAX_AGE = 0.2        # lowstate がこれ以上古ければ実行しない（秒）
LOWCMD_MIN_HZ = 50.0       # 立位制御が rt/lowcmd を出している目安（ai 稼働中は約 1000 Hz、ダンピングは 0）
MAX_TILT = 0.25            # 直立とみなす傾き（rad）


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

    def preflight(self):
        return []

    def read(self):
        e = self.env
        return e.d.qpos[e.q_adr[e.arm_idx]].copy(), e.d.qvel[e.v_adr[e.arm_idx]].copy()

    def command(self, q_target):
        e = self.env
        e.q_hold[e.arm_idx] = q_target
        for _ in range(CTRL_DT_STEPS):
            e._pd(e.q_hold); mujoco.mj_step(e.m, e.d)

    def engage(self): pass
    def release(self, fast=False): pass


class UnitreeBackend:
    """実機（G1 29DoF）。unitree_sdk2_python の arm_sdk。作りは実機で確認済みの再生（arm_replay）に合わせた。"""

    def __init__(self, iface: str):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(DDS_DOMAIN_ID, iface)
        self._lock, self._state, self._t, self._cmd_count, self._policy_waist = threading.Lock(), None, 0.0, 0, None
        self._sub_state = ChannelSubscriber(LOWSTATE_TOPIC, LowState_); self._sub_state.Init(self._on_state, 10)
        self._sub_cmd = ChannelSubscriber(LOWCMD_TOPIC, LowCmd_); self._sub_cmd.Init(self._on_cmd, 10)
        self._pub = ChannelPublisher(ARM_SDK_TOPIC, LowCmd_); self._pub.Init()
        self._cmd, self._crc, self.weight, self._last_q = unitree_hg_msg_dds__LowCmd_(), CRC(), 0.0, None
        t0 = time.monotonic()
        while self._state is None:
            if time.monotonic() - t0 > 10: raise RuntimeError("rt/lowstate が来ない。ネットワークとインターフェース名を確認する")
            time.sleep(0.05)
        self._hold_left = np.array([self._state.motor_state[j].q for j in LEFT_ARM])

    def _on_state(self, msg):
        with self._lock: self._state, self._t = msg, time.monotonic()

    def _on_cmd(self, msg):
        waist = np.array([[msg.motor_cmd[i].q, msg.motor_cmd[i].kp, msg.motor_cmd[i].kd] for i in WAIST])
        with self._lock: self._cmd_count, self._policy_waist = self._cmd_count + 1, waist

    def preflight(self):
        """送る前の確認。問題の文字列のリスト（空なら OK）。何も送らない。"""
        bad, s = [], self._state
        with self._lock: age, c0 = time.monotonic() - self._t, self._cmd_count
        if age > STATE_MAX_AGE: bad.append(f"rt/lowstate が古い（{age:.2f} 秒）")
        time.sleep(1.0)
        with self._lock: hz, w = self._cmd_count - c0, None if self._policy_waist is None else self._policy_waist.copy()
        if hz < LOWCMD_MIN_HZ: bad.append(f"rt/lowcmd が {hz:.0f} Hz。純正の立位制御が動いていない（ダンピング中は arm_sdk は効かない）")
        if any(int(s.motor_state[j].mode) != 1 for j in LEG): bad.append("脚のモータが通電していない")
        roll, pitch, _ = s.imu_state.rpy
        if max(abs(roll), abs(pitch)) > MAX_TILT: bad.append(f"傾きが大きい（{max(abs(roll), abs(pitch)):.2f} rad）")
        if w is None or w[:, 1].min() <= 0: bad.append("立位制御の腰の目標・kp を読めない")
        else: self._waist = w
        return bad

    def read(self):
        ms = self._state.motor_state
        return np.array([ms[j].q for j in RIGHT_ARM]), np.array([ms[j].dq for j in RIGHT_ARM])

    def command(self, q_right):
        cmd, self._last_q = self._cmd, np.asarray(q_right, float).copy()
        cmd.mode_machine, cmd.mode_pr = self._state.mode_machine, 0
        for k, j in enumerate(WAIST):  # 立位制御と同じ条件で腰を支える
            m = cmd.motor_cmd[j]; m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(self._waist[k, 0]), 0.0, 0.0, float(self._waist[k, 1]), float(self._waist[k, 2])
        for j, q in list(zip(LEFT_ARM, self._hold_left)) + list(zip(RIGHT_ARM, q_right)):
            m = cmd.motor_cmd[j]; m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q), 0.0, 0.0, KP_REAL, KD_REAL
        cmd.motor_cmd[WEIGHT_INDEX].q = float(self.weight)
        cmd.crc = self._crc.Crc(cmd)
        self._pub.Write(cmd)

    def _ramp(self, to, seconds):
        q, _ = self.read(); n = max(int(seconds / CONTROL_DT), 1); w0 = self.weight
        for i in range(1, n + 1):  # 指令は現在姿勢のまま、重みだけを動かす
            self.weight = w0 + (to - w0) * i / n; self.command(q); time.sleep(CONTROL_DT)

    def engage(self): self._ramp(1.0, ENGAGE_SECONDS)
    def release(self, fast=False): self._ramp(0.0, FAST_RELEASE_SECONDS if fast else RELEASE_SECONDS)


def run(backend, model, env: G1ReachEnv, target_pelvis, max_steps=300, action_scale=REAL_ACTION_SCALE, real=False):
    """方策のループ。target_pelvis は骨盤座標の目標 (x, y, z)。結果の dict を返す。"""
    kin, target = Kinematics(env), np.asarray(target_pelvis, float) + [0, 0, PELVIS_Z]
    lo, hi = env.arm_range[:, 0] + RANGE_MARGIN, env.arm_range[:, 1] - RANGE_MARGIN
    problems = backend.preflight()
    if problems: raise RuntimeError("起動前の確認で外れた（何も送っていない）: " + " / ".join(problems))
    q, _ = backend.read()
    if np.abs(q).max() > START_TOLERANCE:
        raise RuntimeError(f"開始姿勢が 0 姿勢から離れている（最大 {np.abs(q).max():.2f} rad）。腕を下ろしてから実行する")
    cmd, hit_at, last_d, status, fast, t = q.copy(), None, None, "timeout", False, -1
    try:
        backend.engage()
        for t in range(max_steps):
            q, qd = backend.read()
            if np.abs(q - cmd).max() > MAX_TRACKING_ERROR:
                status, fast = f"stopped: tracking error {np.abs(q - cmd).max():.2f} rad", True; break
            ee = kin.ee_world(q); last_d = float(np.linalg.norm(target - ee))
            if last_d <= REACH_EPS:
                hit_at, status = t, "reached"; break
            obs = {"observation": np.concatenate([q, qd * 0.1, ee]).astype(np.float32)[None],
                   "achieved_goal": ee.astype(np.float32)[None], "desired_goal": target.astype(np.float32)[None]}
            a = np.clip(model.predict(obs, deterministic=True)[0][0], -1, 1)
            cmd = np.clip(cmd + action_scale * a, lo, hi)
            backend.command(cmd)
            if real: time.sleep(CONTROL_DT)
    finally:
        backend.release(fast=fast)  # 例外・Ctrl-C でも、重みを戻してロボット本体の制御へ返す（通信断では戻らない）
    return {"status": status, "steps": t + 1, "final_dist_m": last_d, "reached_at": hit_at}
