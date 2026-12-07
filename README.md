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
- 実機（G1 29DoF）へ出す制御ループ。純正の立位制御は残し、`rt/arm_sdk` で腕だけを借りる。確認済みの作りに合わせた（`docs/deploy.md`。**この方策の実機実行は未確認**）

## 動かす（bash で 1 コマンドずつ）
```bash
./run.sh setup   # venv と依存（torch を含むので数分）
./run.sh fetch   # 公式の G1 モデルを取る（約 54 MB）
./run.sh eval    # 学習済み（pretrained/reach）を数値で評価。--random で比較
./run.sh train --steps 60000   # 自分で学習（CPU で約 15 分）→ runs/reach.zip
./run.sh sim     # 実機と同じ制御ループを sim で通す（TARGET="x y z" で目標を変える）
./run.sh real <iface>          # 実機（右腕のみ・脚と腰は本体の立位制御）。docs/deploy.md を先に読む
```
流れ: 学習（SAC+HER）→ sim で数値評価 → sim でデプロイのループ確認 → 実機（未検証）。

## 結果（2026-12-07、30 エピソード、シード 5000〜5029）
| 項目 | 学習済み | 目安にした基準 |
|---|---|---|
| 成功（最後に 3 cm 以内） | 25〜27/30 | 28/30 以上 → **未達** |
| 到達後に 3 cm を超えて離れた | 2〜4/27 | 0 → **未達** |
| 腕の最大めり込み | 5.2〜5.7 mm | 2 mm 未満 → **未達** |
| 脚・腰の最大ずれ | 0.033 rad | 0.07 以下 → 達成 |
| 手先の直線度（1 = 一直線） | 中央値 0.58 | 基準なし |

ランダム行動は 0/30。数値は環境（依存のバージョン）で少し揺れる。新しく clone した別環境（Python 3.14）で、`./run.sh train --steps 60000`（約 17 分）から評価まで通し、同じ水準（成功 27/30）だった。基準は結果を見る前に私たちが決めた値で、業界の標準ではない。
基準を満たしていない所は、改善の余地として残してある（接触の罰を強くする、学習を長くする、など）。

## 限界（正直に）
- **この方策を実機で動かしたことは無い。** デプロイのコードは、実機で確認済みの arm_sdk の作りに合わせたが、動かしたのは sim だけ。目標位置を得る知覚も無い。机の寸法、骨盤の高さ、PD ゲインは仮の値。
- 脚と腰は、可動域で固定した理想化。G1 は直立で歩かない前提。
- 目標は「腕をランダムに振った手先の位置」で、実際の物の位置ではない。
- 設定とステップ数のどちらが効いたか（`docs/pitfalls.md` の 4）は切り分けていない。
- めり込み 5.3 mm が、モデル側の重なりか本当の接触かは確認していない。

## 構成
```
run.sh                 入口（setup / fetch / train / eval / sim / real）
g1_reach/env.py        環境（Dict 観測・疎報酬・接触の罰）
g1_reach/deploy.py     制御ループ（SimBackend / UnitreeBackend）と安全
scripts/               fetch_model / train / evaluate / deploy
docs/concepts.md       報酬の考え方（文章だけ）
docs/pitfalls.md       つまずきやすい所
docs/deploy.md         実機へのデプロイ
pretrained/reach.zip   学習済みの重み
```

## 参考にしたもの
- [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics)（Fetch の環境の形）
- [rl-baselines3-zoo](https://github.com/DLR-RM/rl-baselines3-zoo)（FetchReach のハイパーパラメータ）
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)（SAC、HER）
- [lerobot/unitree-g1-mujoco](https://huggingface.co/lerobot/unitree-g1-mujoco)（G1 + Dex1-1 のモデル。このリポジトリには含めず、取得スクリプトで取る）

## ライセンス
MIT（コード）。G1 のモデルは取得元のライセンスに従う。
