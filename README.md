# g1-reach-rl-starter

Unitree G1 の右腕を、強化学習（SAC + HER）で「机の前の目標へ手を伸ばす」まで動かす入門。MuJoCo の sim だけ。
**強化学習のみ**の教材で、到達までを教える。物をつかむ・運ぶ・組み立てる課題は含まない（それは各チームの課題）。
**模倣学習（テレオペのデータ → ACT など）は、このリポジトリには入っていない。**

## 持ち帰れるもの
- G1（公式 MuJoCo モデル、Dex1-1 付き）を Gymnasium 環境にする書き方（`g1_reach/env.py`、約 140 行）
- 既存のレシピ（Gymnasium-Robotics の Fetch と同じ形、SB3 の SAC+HER、rl-zoo の設定）をそのまま使う手順
- 学習の良し悪しを、目視ではなく数値で判定するスクリプト（`scripts/evaluate.py`）
- 踏んだ落とし穴の一覧（`docs/pitfalls.md`）
- 学習済みの重み（`pretrained/reach.zip`）

## 動かす
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_model.py                      # 公式モデルを取る（約 54 MB）
python scripts/evaluate.py --model pretrained/reach # 学習済みを評価
python scripts/train.py --steps 60000              # 自分で学習（CPU で約 15 分）
python scripts/evaluate.py --random                # 比較: ランダム行動
```

## 結果（2026-12-07、30 エピソード、シード 5000〜5029）
| 項目 | 学習済み | 目安にした基準 |
|---|---|---|
| 成功（最後に 3 cm 以内） | 25/30 | 28/30 以上 → **未達** |
| 到達後に 3 cm を超えて離れた | 4/27 | 0 → **未達** |
| 腕の最大めり込み | 5.3 mm | 2 mm 未満 → **未達** |
| 脚・腰の最大ずれ | 0.033 rad | 0.07 以下 → 達成 |
| 手先の直線度（1 = 一直線） | 中央値 0.58 | 基準なし |

ランダム行動は 0/30。基準は結果を見る前に私たちが決めた値で、業界の標準ではない。
基準を満たしていない所は、改善の余地として残してある（接触の罰を強くする、学習を長くする、など）。

## 限界（正直に）
- **sim のみ。実機では確認していない。** 机の寸法、骨盤の高さ、PD ゲインは仮の値。
- 脚と腰は、可動域で固定した理想化。G1 は直立で歩かない前提。
- 目標は「腕をランダムに振った手先の位置」で、実際の物の位置ではない。
- 設定とステップ数のどちらが効いたか（`docs/pitfalls.md` の 4）は切り分けていない。
- めり込み 5.3 mm が、モデル側の重なりか本当の接触かは確認していない。

## 構成
```
g1_reach/env.py        環境（Dict 観測・疎報酬・接触の罰）
scripts/               fetch_model / train / evaluate
docs/concepts.md       報酬の考え方（文章だけ）
docs/pitfalls.md       つまずきやすい所
pretrained/reach.zip   学習済みの重み
```

## 参考にしたもの
- [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics)（Fetch の環境の形）
- [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo)（FetchReach のハイパーパラメータ）
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)（SAC、HER）
- [lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco)（G1 + Dex1-1 のモデル。このリポジトリには含めず、取得スクリプトで取る）

## ライセンス
MIT（コード）。G1 のモデルは取得元のライセンスに従う。
