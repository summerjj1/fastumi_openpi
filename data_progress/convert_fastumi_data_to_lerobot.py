"""
Script to convert Fastumi HDF5 data to the LeRobot dataset v2.0 format
Example
-------
```bash

export HF_LEROBOT_HOME=/mnt/shared-storage-user/internvla/Users/zhaxizhuoma/lerobot_home

python /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/fastumi/convert_fastumi_data_to_lerobot.py \
  --raw-dir /mnt/shared-storage-user/zhaxizhuoma/data/FastUMI/unplug_charger/hdf5_merge_step1_delta \
  --repo-id fastumi_delta/unplug_charger \
  --task  "unplug charger then put it on the table" \
  --fps 20 \
  --output-dir /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/FastUMI/lerobot_data \
  --mode image
```
"""
import dataclasses
import os
import shutil
from pathlib import Path
from typing import Literal, List, Dict, Tuple

import h5py
import numpy as np
import torch
import tqdm
import tyro
import os
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Literal, List, Dict, Tuple, Optional, Union

import h5py
import numpy as np
import torch
import tqdm
import tyro
import matplotlib.pyplot as plt

# Optional: add your compliance repo for VirtualTargetEstimatorV2
import sys
os.environ['HF_LEROBOT_HOME'] = '/mnt/shared-storage-user/internvla/Users/zhaxizhuoma/lerobot_home'

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset  # noqa: F401
from spatialmath.base import q2r, r2q  # noqa: F401
from spatialmath import SE3, SO3, UnitQuaternion  # noqa: F401
import concurrent.futures  # noqa: F401

# ==== LeRobot imports ====
try:
    from lerobot.common.constants import HF_LEROBOT_HOME
except Exception:
    # Fallback for older versions
    from lerobot.constants import HF_LEROBOT_HOME  # type: ignore

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 1e-4
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


# ---------------------------------------------------------------------------
# Dataset creation utilities
# ---------------------------------------------------------------------------

def create_empty_dataset(
    repo_id: str,
    fps: int,
    robot_type: str = "fastumi",
    mode: Literal["video", "image"] = "video",
    *,
    has_velocity: bool = False,
    has_effort: bool = False,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    """Initialise an empty LeRobot dataset ready to receive frames."""

    # FastUMI state definition: (x, y, z, qw, qx, qy, qz, gripper_width)
    state_names = [
        "x",
        "y",
        "z",
        "qx",
        "qy",
        "qz",
        "qw",
        "gripper_width",
    ]

    cameras = ["front"]  # only a single RGB camera

    features: Dict[str, Dict[str, object]] = {
        "observation.state": {
            "dtype": "float64",
            "shape": (len(state_names),),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names":[
                    "x",
                    "y",
                    "z",
                    "qx",
                    "qy",
                    "qz",
                    "qw",
                    "gripper_width",
                ],
        },
    }

    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float64",
            "shape": (len(state_names),),
            "names": state_names,
        }

    if has_effort:
        features["observation.effort"] = {
            "dtype": "float64",
            "shape": (len(state_names),),
            "names": state_names,
        }

    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (224, 224, 3),  # (H, W, C) 224p RGB
            "names": ["height", "width", "channels"],
        }

    # Clear previous dataset folder if it already exists
    if (HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _load_images(ep: h5py.File, cameras: List[str]) -> Dict[str, np.ndarray]:
    """加载并处理视频帧：解码（如有需要）、裁剪左右各13%、缩放。"""
    import cv2  # 本地导入避免额外依赖
    imgs: Dict[str, np.ndarray] = {}

    for cam in cameras:
        ds = ep[f"/observations/images/{cam}"]
        # 解码
        if ds.ndim == 4:
            arr = ds[:]                  # shape (T, H, W, 3) BGR
            arr = arr[..., ::-1]         # convert BGR→RGB 
        else:
            # JPEG bytes，需要逐帧解码
            decoded: List[np.ndarray] = []
            for buf in ds:
                bgr = cv2.imdecode(buf, 1)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                decoded.append(rgb)
            arr = np.stack(decoded, axis=0)  # (T, H, W, 3)

        # 计算裁剪范围：左右各13%
        T, H, W, C = arr.shape
        left = int(0.13 * W)
        right = W - left
        cropped = arr[:, :, left:right, :]  # (T, H, W*0.74, 3)

        # 缩放到 256×256
        resized_frames = []
        for frame in cropped:
            # 注意：cv2.resize 的尺寸参数是 (宽, 高)
            frame_resized = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
            resized_frames.append(frame_resized)
        imgs[cam] = np.stack(resized_frames, axis=0)  # (T, 224, 224, 3)

    return imgs


def _load_episode(ep_path: Path) -> Tuple[
    Dict[str, np.ndarray],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    cameras = ["front"]
    with h5py.File(ep_path, "r") as ep:
        state = torch.from_numpy(ep["/observations/qpos"][:])  # (T, 8)
        action = torch.from_numpy(ep["/action"][:])           # (T, 7)

        velocity = None  # FastUMI data do not contain these by default
        effort = None

        imgs = _load_images(ep, cameras)

    return imgs, state, action, velocity, effort


def _add_episode(
    dataset: LeRobotDataset,
    ep_path: Path,
    task: str,
):
    imgs, state, action, velocity, effort = _load_episode(ep_path)

    for i in range(state.shape[0]):
        frame = {
            "task": task,
            "observation.state": state[i],
            "action": action[i],
        }
        for cam, arr in imgs.items():
            frame[f"observation.images.{cam}"] = arr[i]
        if velocity is not None:
            frame["observation.velocity"] = velocity[i]
        if effort is not None:
            frame["observation.effort"] = effort[i]
        dataset.add_frame(frame)

    dataset.save_episode()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def port_fastumi(
    *,
    raw_dir: Path,
    repo_id: str,
    task: str = "DEBUG",
    fps: int = 20,
    output_dir: Path | None = None,
    raw_repo_id: str | None = None,
    episodes: List[int] | None = None,
    push_to_hub: bool = False,
    mode: Literal["video", "image"] = "image",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    """Convert FastUMI episodes to LeRobot dataset format."""

    # ---------------------------------------------------------------------
    # 1. Gather raw episodes ------------------------------------------------
    # ---------------------------------------------------------------------
    if not raw_dir.exists():
        if raw_repo_id is None:
            raise FileNotFoundError(
                f"{raw_dir} does not exist and --raw-repo-id was not provided."
            )
        download_raw(raw_dir, repo_id=raw_repo_id)

    hdf5_files: List[Path] = sorted(raw_dir.rglob("*.hdf5"))
    if not hdf5_files:
        raise RuntimeError(f"No .hdf5 files found under {raw_dir}")

    if episodes is None:
        ep_indices = range(len(hdf5_files))
    else:
        ep_indices = episodes

    # ---------------------------------------------------------------------
    # 2. Create empty dataset container -----------------------------------
    # ---------------------------------------------------------------------
    dataset = create_empty_dataset(
        repo_id=repo_id,
        fps=fps,
        robot_type="fastumi",
        mode=mode,
        has_velocity=False,
        has_effort=False,
        dataset_config=dataset_config,
    )

    # ---------------------------------------------------------------------
    # 3. Populate dataset ---------------------------------------------------
    # ---------------------------------------------------------------------
    for idx in tqdm.tqdm(ep_indices, desc="Converting episodes"):
        _add_episode(dataset, hdf5_files[idx], task)

    if hasattr(dataset, "consolidate"):
        dataset.consolidate()
    elif hasattr(dataset, "finalize"):
        dataset.finalize()
    elif hasattr(dataset, "close"):
        dataset.close()    

    # ---------------------------------------------------------------------
    # 4. Persist to custom output location if requested --------------------
    # ---------------------------------------------------------------------
    if output_dir is not None:
        target = output_dir / repo_id
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(HF_LEROBOT_HOME / repo_id, target)
        print(f"[Info] Dataset copied to {target}")

    # ---------------------------------------------------------------------
    # 5. Push to Hub (optional) --------------------------------------------
    # ---------------------------------------------------------------------
    if push_to_hub:
        dataset.push_to_hub()


# ---------------------------------------------------------------------------
# CLI wrapper
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tyro.cli(port_fastumi)
