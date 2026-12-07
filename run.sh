#!/usr/bin/env bash
# G1 右腕の到達: 環境づくり → モデル取得 → 学習 → sim 評価 → sim/実機デプロイ を 1 コマンドずつ。
# 使い方: ./run.sh {setup|fetch|train|eval|sim|real} [引数]
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"
TARGET="${TARGET:-0.45 -0.20 0.15}"   # 骨盤座標の目標 (x y z) [m]
cmd="${1:-help}"; shift || true
case "$cmd" in
  setup) python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && echo "ok: .venv" ;;
  fetch) $PY scripts/fetch_model.py ;;
  train) $PY scripts/train.py "$@" ;;                              # 例: ./run.sh train --steps 60000
  eval)  $PY scripts/evaluate.py "$@" ;;                           # 既定は pretrained/reach。--model runs/reach で自分の学習結果
  sim)   $PY scripts/deploy.py --target $TARGET "$@" ;;            # 実機と同じ制御ループを sim で通す
  real)  [ $# -ge 1 ] || { echo "使い方: ./run.sh real <ネットワークインターフェース名>（docs/deploy.md を先に読む。未検証）"; exit 2; }
         iface="$1"; shift; $PY scripts/deploy.py --target $TARGET --robot "$iface" "$@" ;;
  *) sed -n '2,3p' "$0"; echo "TARGET=\"x y z\" ./run.sh sim  で目標を変える" ;;
esac
