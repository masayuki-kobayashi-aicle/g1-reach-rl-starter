"""公式の G1 モデル（lerobot/unitree-g1-mujoco、Dex1-1 付き）を models/ に取る（約 54 MB）。

使い方: python scripts/fetch_model.py
"""
from huggingface_hub import snapshot_download

REPO = "lerobot/unitree-g1-mujoco"
DEST = "models/unitree-g1-mujoco"
PATTERNS = ["assets/*.xml", "assets/meshes/*", "assets/dex1_1/*", "assets/dex1_1/**"]

path = snapshot_download(REPO, local_dir=DEST, allow_patterns=PATTERNS)
print("saved:", path, "\nscene:", f"{DEST}/assets/scene_33dof.xml")
