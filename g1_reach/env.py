"""G1 右腕の到達（reach）環境。Gymnasium-Robotics の Fetch と同じ形（Dict 観測＋疎報酬）なので、
Stable-Baselines3 の SAC + HER がそのまま使える。

設定は仮のもの（実機の測定値ではない）:
- 骨盤は床から 0.759 m に固定（足裏が床に付く高さ）。G1 は直立のまま歩かない。
- 脚と腰は、立ち姿勢の例（LEG_Q / WAIST_Q）の ±LOCK_WIDTH に可動域で固定する（理想化）。
- 机は 140x70 cm、天面 z=0.759、前縁 x=0.25 の箱。
- 目標は、右腕の関節をランダムに振った手先の位置（届く位置だけ）。
"""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

PELVIS_Z = 0.759
TABLE_TOP_Z, TABLE_FRONT_X, TABLE_W, TABLE_D = 0.759, 0.25, 1.40, 0.70
LEG_Q = [-0.39, 0.17, 0.19, 0.60, -0.19, -0.03, -0.41, -0.09, -0.03, 0.60, -0.19, 0.00]
WAIST_Q = [0.01, 0.01, 0.09]
LOCK_WIDTH = 0.001
ARM = ["right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
       "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
ARM_BODIES = ["right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
              "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link"]
KP_ARM, KD_ARM = 60.0, 3.0     # 仮の PD ゲイン（実機の値ではない）
KP_HOLD, KD_HOLD = 300.0, 10.0  # 腕以外
ACTION_SCALE = 0.15  # rad / step
CTRL_DT_STEPS = 5    # 0.004 s * 5 = 20 ms
REACH_EPS = 0.03     # 3 cm 以内で成功
TARGET_Z_MAX = 1.0
COLLISION_DEPTH = 0.002   # 腕が他のリンクに 2 mm 以上食い込んだら接触
COLLISION_PENALTY = 1.0   # 接触したステップの罰（疎報酬の -1 と同じ大きさ）


def build_model(xml_path: str) -> mujoco.MjModel:
    """公式モデルから浮遊ベースを外し、骨盤を固定して、机を足す。"""
    spec = mujoco.MjSpec.from_file(xml_path)
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
    spec.body("pelvis").pos = [0, 0, PELVIS_Z]
    spec.worldbody.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[TABLE_D / 2, TABLE_W / 2, TABLE_TOP_Z / 2],
        pos=[TABLE_FRONT_X + TABLE_D / 2, 0, TABLE_TOP_Z / 2], rgba=[0.05, 0.05, 0.05, 1])
    return spec.compile()


class G1ReachEnv(gym.Env):
    """観測: observation(17)=腕の角度7+速度7(x0.1)+手先位置3, achieved_goal(3)=手先, desired_goal(3)=目標。
    行動: 7 関節の角度指令の増分（[-1,1] x ACTION_SCALE rad）。報酬: 疎（3 cm 以内で 0、外で -1）、
    腕が他のリンクに食い込んだステップは更に -COLLISION_PENALTY。50 ステップで打ち切り。"""

    def __init__(self, xml_path: str, max_steps: int = 50, seed: int = 0):
        self.m = build_model(xml_path)
        self.d = mujoco.MjData(self.m)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        J, A = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR
        self.act_names = [mujoco.mj_id2name(self.m, A, a) for a in range(self.m.nu)]
        jid = lambda a: mujoco.mj_name2id(self.m, J, a if a.endswith("joint") or "dex1" in a else a + "_joint")
        self.q_adr = np.array([self.m.jnt_qposadr[jid(a)] for a in self.act_names])
        self.v_adr = np.array([self.m.jnt_dofadr[jid(a)] for a in self.act_names])
        self.arm_idx = np.array([self.act_names.index(a) for a in ARM])
        self.arm_range = np.array([self.m.jnt_range[jid(a)] for a in ARM])
        self.ctrl_lim = self.m.actuator_ctrlrange.copy()
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")
        self.kp = np.full(self.m.nu, KP_HOLD); self.kd = np.full(self.m.nu, KD_HOLD)
        self.kp[self.arm_idx], self.kd[self.arm_idx] = KP_ARM, KD_ARM
        self.q_hold = np.zeros(self.m.nu)
        self.q_hold[:12], self.q_hold[12:15] = LEG_Q, WAIST_Q
        for i in range(15):  # 脚 12 + 腰 3 を可動域で固定
            j = int(np.where(self.m.jnt_qposadr == self.q_adr[i])[0][0])
            self.m.jnt_limited[j] = 1
            self.m.jnt_range[j] = [self.q_hold[i] - LOCK_WIDTH, self.q_hold[i] + LOCK_WIDTH]
        self.arm_body_ids = {self.m.body(n).id for n in ARM_BODIES}
        box = lambda n: spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.observation_space = spaces.Dict(observation=box(17), achieved_goal=box(3), desired_goal=box(3))
        self.action_space = spaces.Box(-1, 1, (7,), np.float32)

    # --- 物理 ---
    def ee(self):
        return self.d.site_xpos[self.site].copy()

    def _pd(self, target):
        """トルク駆動のモデルなので PD を自分で書く。重力補償（qfrc_bias）が要る。"""
        q, qd = self.d.qpos[self.q_adr], self.d.qvel[self.v_adr]
        tau = self.kp * (target - q) - self.kd * qd + self.d.qfrc_bias[self.v_adr]
        self.d.ctrl[:] = np.clip(tau, self.ctrl_lim[:, 0], self.ctrl_lim[:, 1])

    def _settle(self, q_arm, steps=250):
        self.q_hold[self.arm_idx] = q_arm
        for _ in range(steps):
            self._pd(self.q_hold)
            mujoco.mj_step(self.m, self.d)

    def _reset_pose(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = self.q_hold
        mujoco.mj_forward(self.m, self.d)

    def collided(self) -> bool:
        """腕が、腕以外のリンク（体・机）に食い込んでいるか。"""
        for c in self.d.contact[:self.d.ncon]:
            if c.dist >= -COLLISION_DEPTH:
                continue
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if (b1 in self.arm_body_ids) != (b2 in self.arm_body_ids):
                return True
        return False

    # --- 目標 ---
    def _sample_target(self):
        lo, hi = self.arm_range[:, 0] * 0.5, self.arm_range[:, 1] * 0.5
        for _ in range(50):
            self._reset_pose()
            self._settle(self.rng.uniform(lo, hi))
            p = self.ee()
            if p[0] > TABLE_FRONT_X and TABLE_TOP_Z + 0.03 < p[2] < TARGET_Z_MAX:
                return p
        return p

    # --- Gymnasium ---
    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """HER が目標を差し替えて呼ぶ。接触の罰は元の遷移（info）のまま残す。"""
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        r = -(d > REACH_EPS).astype(np.float32)
        if info is not None:
            infos = info if isinstance(info, (list, tuple, np.ndarray)) else [info]
            coll = np.array([bool(i.get("collision", False)) for i in infos], dtype=np.float32)
            r = r - COLLISION_PENALTY * coll.reshape(r.shape)
        return r.astype(np.float32)

    def _obs(self):
        q = self.d.qpos[self.q_adr[self.arm_idx]]
        qd = self.d.qvel[self.v_adr[self.arm_idx]]
        e = self.ee()
        return {"observation": np.concatenate([q, qd * 0.1, e]).astype(np.float32),
                "achieved_goal": e.astype(np.float32), "desired_goal": self.target.astype(np.float32)}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.target = self._sample_target()
        self._reset_pose()
        self._settle(np.zeros(7))
        self.cmd = np.zeros(7)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(action, -1, 1)
        self.cmd = np.clip(self.cmd + ACTION_SCALE * a, self.arm_range[:, 0], self.arm_range[:, 1])
        self.q_hold[self.arm_idx] = self.cmd
        for _ in range(CTRL_DT_STEPS):
            self._pd(self.q_hold)
            mujoco.mj_step(self.m, self.d)
        self.t += 1
        obs = self._obs()
        info = {"collision": self.collided()}
        r = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info))
        info["is_success"] = bool(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]) <= REACH_EPS)
        return obs, r, False, self.t >= self.max_steps, info
