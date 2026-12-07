# つまずきやすい所（実際に踏んだもの）

2026-12-07 に、この環境を作る中で踏んだものだけを書く。

## 1. G1 のモデルはトルク駆動で、重力補償が要る
`lerobot/unitree-g1-mujoco` のアクチュエータは位置ではなくトルク。`ctrl` に角度を入れても動かない。
`tau = kp*(目標-現在) - kd*速度 + qfrc_bias` を自分で計算して `ctrl` に入れる（`g1_reach/env.py` の `_pd`）。
`qfrc_bias`（重力・コリオリ）を足さないと、腕が垂れる。

## 2. 浮遊ベースを外し、骨盤を固定する
公式モデルは浮遊ベースつき。そのまま脚を制御すると倒れる。`MjSpec` で自由関節を消し、骨盤の高さを固定する。
（腰・脚を PD で保持しただけだと、腕の反力で腰が約 0.29 rad ずれた。可動域で固定すると約 0.03 rad になる。）

## 3. 腕が自分の体に食い込む
学習しただけの到達では、手首が骨盤や股関節リンクに最大 10.8 mm 食い込んだ。
接触した遷移に罰（報酬 -1）を足して学習し直す。HER は目標を差し替えて報酬を再計算するので、
接触の有無は `info` に入れ、`compute_reward` で読む（`g1_reach/env.py`）。

## 4. SAC + HER は既定設定だと学習しない
SB3 の SAC 既定（batch 256 など）では 3 万ステップで 0/30。rl-zoo の FetchReach の設定
（gamma 0.95、batch 2048、lr 1e-3、tau 0.05、net 64x64）にすると学習した。
設定とステップ数のどちらが効いたかは切り分けていない。

## 5. HER の保存モデルは、読み込みに環境が要る
`SAC.load(path)` だけだと `You must pass an environment when using HerReplayBuffer`。`SAC.load(path, env=env)`。

## 6. Gymnasium-Robotics の Fetch は MuJoCo 3.17 で動かない
`set_joint_qpos` の assert で落ちた。Fetch を試すなら `mujoco>=3.3,<3.4`。この環境（G1）は 3.17 で動く。

## 7. Mac の Python は `-I` で動かす
ダウンロードしたものを置いたディレクトリでは動かさない（`python -I`、スクリプトは別ディレクトリ）。
