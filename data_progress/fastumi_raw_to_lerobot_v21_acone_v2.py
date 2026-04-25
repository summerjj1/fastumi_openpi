#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parallel Convert FastUMI rawdata -> LeRobot dataset v2.0 format (safe, deterministic)

Pipeline (safe two-stage):
A) Worker processes (parallel per-session):
   - Read video frames (downsample), align traj/clamp, apply Step1, resize images
   - Filter static frames based on End-Effector motion thresholds
   - Dump episode payload to tmp .npz (no dataset writing)
B) Main process (serial, in session order):
   - Load .npz and write into ONE LeRobotDataset via add_frame + save_episode

conda activate f2
export HF_LEROBOT_HOME=/mnt/shared-storage-gpfs2/internvla-gpfs2/zhaxizhuoma/lerobot_home

  python /mnt/shared-storage-gpfs2/internvla-gpfs2/zhaxizhuoma/data/dataprocess_new/fastumi_raw_to_lerobot_v21_acone_v2.py \
  --raw-dir /mnt/shared-storage-gpfs2/internvla-gpfs2/zhaxizhuoma/fastumi_data_soft/20260319H093 \
  --repo-id fastumi_new_soft/20260319H093_v2\
  --task "Fold a green,pink,yellow and blue square towel" \
  --fps 20 \
  --traj-source merge \
  --mode image \
  --workers 8 \
  --max-inflight 16 \
  --tmp-dir /dev/shm/fastumi_tmp \
  --image-writer-processes 8 \
  --image-writer-threads 8 \
  --next

This avoids dataset corruption (no concurrent writes to LeRobotDataset).
"""

import argparse
import dataclasses
import os
import shutil
import traceback
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import tqdm
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from scipy.spatial.transform import Rotation as R

try:
    from lerobot.common.constants import HF_LEROBOT_HOME
except Exception:
    from lerobot.constants import HF_LEROBOT_HOME  

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = False
    tolerance_s: float = 1e-4
    image_writer_processes: int = 8
    image_writer_threads: int = 8
    video_backend: Optional[str] = None


DEFAULT_DATASET_CONFIG = DatasetConfig()

SOURCE_CAMERA_FPS = 60
STATE_NAMES_8 = ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper_width"]

STEP1_CFG_LEFT = {
    "base_x": 0.00,
    "base_y": 0.04,
    "base_z": 0.09,
    "base_euler_deg": [0, 0, 0.0],
    "max_gripper": 84.0,
}

STEP1_CFG_RIGHT = {
    "base_x": 0.00,
    "base_y": 0.00,
    "base_z": 0.13,
    "base_euler_deg": [0, 0, 0.0],
    "max_gripper": 84.0,
}

# ==========================================
# 静止帧过滤函数 (保留鲁棒性检测)
# ==========================================
def filter_static_frames(states: np.ndarray, pos_threshold=0.001, rot_threshold=0.01) -> np.ndarray:
    """
    通过计算相邻帧的末端位移和旋转量来识别静止帧。
    pos_threshold: 1mm
    rot_threshold: 0.01 rad
    """
    T = states.shape[0]
    if T <= 1:
        return np.ones(T, dtype=bool)

    def check_arm_motion(arm_states):
        pos = arm_states[:, :3]
        quat = arm_states[:, 3:7]
        # 计算 L2 范数位移
        pos_diff = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        
        rot_diff = []
        for i in range(len(arm_states) - 1):
            try:
                r1 = R.from_quat(quat[i])
                r2 = R.from_quat(quat[i+1])
                # 计算旋转向量的模长作为角度变化
                angle_vec = (r1.inv() * r2).as_rotvec()
                rot_diff.append(np.linalg.norm(angle_vec))
            except Exception:
                rot_diff.append(0.0)
        rot_diff = np.array(rot_diff)
        return (pos_diff > pos_threshold) | (rot_diff > rot_threshold)

    if states.shape[1] == 8:
        motion_mask = check_arm_motion(states)
    else:
        # 双臂逻辑：只要有一个动，就保留
        mask_l = check_arm_motion(states[:, :8])
        mask_r = check_arm_motion(states[:, 8:])
        motion_mask = mask_l | mask_r

    valid_mask = np.ones(T, dtype=bool)
    valid_mask[:-1] = motion_mask
    return valid_mask


def find_all_sessions(raw_root: Path) -> List[Path]:
    found: List[Path] = []
    for r, dirs, _files in os.walk(raw_root):
        for d in dirs:
            if d.startswith("session"):
                found.append(Path(r) / d)
    return sorted(found)


def detect_layout(session_path: Path) -> Tuple[str, Dict[str, Path]]:
    if not session_path.is_dir():
        return "invalid", {}

    subdirs = [p for p in session_path.iterdir() if p.is_dir()]
    left = next((p for p in subdirs if p.name.startswith("left_hand")), None)
    right = next((p for p in subdirs if p.name.startswith("right_hand")), None)

    if left is not None and right is not None:
        return "dual", {"left": left, "right": right}

    if (session_path / "RGB_Images").exists():
        return "single", {"single": session_path}

    return "invalid", {}


def ensure_clamp_csv(data_path: Path) -> None:
    clamp_dir = data_path / "Clamp_Data"
    if not clamp_dir.exists():
        return
    csv_path = clamp_dir / "clamp.csv"
    if csv_path.exists():
        return
    txt_path = clamp_dir / "clamp_data_tum.txt"
    if not txt_path.exists():
        return

    df = pd.read_csv(txt_path, sep=r"\s+", header=None)
    df.columns = ["timestamp", "clamp"]
    df.to_csv(csv_path, index=False)


def read_trj_txt(txt_path: Path) -> pd.DataFrame:
    df = pd.read_csv(txt_path, sep=r"\s+", header=None)
    if df.shape[1] < 8:
        raise ValueError(f"trajectory txt expects >=8 cols, got {df.shape[1]}: {txt_path}")
    df = df.iloc[:, :8]
    df.columns = ["timestamp", "Pos X", "Pos Y", "Pos Z", "Q_X", "Q_Y", "Q_Z", "Q_W"]
    return df


def load_trajectory(data_path: Path, traj_source: str) -> pd.DataFrame:
    if traj_source == "merge":
        trj_dir = data_path / "Merged_Trajectory"
        trj_csv = trj_dir / "merged_trajectory.csv"
        trj_txt = trj_dir / "merged_trajectory.txt"
        if trj_csv.exists():
            df = pd.read_csv(trj_csv)
            cols = ["timestamp", "Pos X", "Pos Y", "Pos Z", "Q_X", "Q_Y", "Q_Z", "Q_W"]
            if all(c in df.columns for c in cols):
                return df[cols]
        if trj_txt.exists():
            return read_trj_txt(trj_txt)
        raise FileNotFoundError(f"No merged_trajectory.(csv|txt) under {trj_dir}")

    if traj_source == "slam":
        slam_dir = data_path / "SLAM_Poses"
        cand = [
            slam_dir / "slam_processed.txt",
            slam_dir / "slam_raw.txt",
            data_path / "slam_processed.txt",
            data_path / "slam_raw.txt",
        ]
        for p in cand:
            if p.exists():
                return read_trj_txt(p)
        raise FileNotFoundError(f"No slam trajectory found.")

    if traj_source == "vive":
        return read_trj_txt(data_path / "Vive_Poses" / "vive_data_tum.txt")

    raise ValueError(f"Unknown traj_source: {traj_source}")


def load_arm_sources(data_path: Path, traj_source: str):
    if not data_path.is_dir():
        return None

    rgb_dir = data_path / "RGB_Images"
    video_path = rgb_dir / "video.mp4"
    ts_path = rgb_dir / "timestamps.csv"
    ensure_clamp_csv(data_path)
    clamp_path = data_path / "Clamp_Data" / "clamp.csv"

    if not (video_path.exists() and ts_path.exists() and clamp_path.exists()):
        return None

    traj = load_trajectory(data_path, traj_source)
    clamp = pd.read_csv(clamp_path)
    timestamps = pd.read_csv(ts_path)

    if "header_stamp" in timestamps.columns:
        timestamps["timestamp"] = timestamps["header_stamp"]
    elif "aligned_stamp" in timestamps.columns:
        timestamps["timestamp"] = timestamps["aligned_stamp"]

    if "frame_index" not in timestamps.columns:
        timestamps["frame_index"] = np.arange(len(timestamps), dtype=int)

    cap = cv2.VideoCapture(str(video_path))
    ok = cap.isOpened()
    cap.release()
    if not ok:
        return None

    return {
        "traj": traj,
        "clamp": clamp,
        "timestamps": timestamps,
        "video_path": video_path,
    }


def build_T_base_to_local(step1_cfg: Dict[str, float]) -> np.ndarray:
    base_x, base_y, base_z = float(step1_cfg["base_x"]), float(step1_cfg["base_y"]), float(step1_cfg["base_z"])
    e = step1_cfg["base_euler_deg"]
    base_roll, base_pitch, base_yaw = np.deg2rad([float(e[0]), float(e[1]), float(e[2])])
    rotation_base_to_local = R.from_euler("xyz", [base_roll, base_pitch, base_yaw]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation_base_to_local
    T[:3, 3] = [base_x, base_y, base_z]
    return T


def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local: np.ndarray):
    rotation_local = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T_local = np.eye(4, dtype=np.float64)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]
    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])
    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]
    rotation_base = R.from_matrix(T_base_r)
    qx_base, qy_base, qz_base, qw_base = rotation_base.as_quat()
    return x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base


def normalize_state_from_raw(pose_row, clamp_value, T_base_to_local, max_gripper) -> np.ndarray:
    x, y, z, qx, qy, qz, qw = [float(v) for v in pose_row.tolist()]
    x_b, y_b, z_b, qx_b, qy_b, qz_b, qw_b = transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local)
    g_norm = float(np.clip(float(clamp_value), 0.0, float(max_gripper))) / float(max_gripper)
    return np.array([x_b, y_b, z_b, qx_b, qy_b, qz_b, qw_b, g_norm], dtype=np.float32)


def build_actions_from_states(states: np.ndarray, use_next: bool) -> np.ndarray:
    if states.size == 0 or not use_next:
        return states.astype(np.float32)
    T = states.shape[0]
    actions = np.zeros_like(states, dtype=np.float32)
    if T > 1:
        actions[:-1] = states[1:].astype(np.float32)
        actions[-1] = states[-1].astype(np.float32)
    else:
        actions[0] = states[0].astype(np.float32)
    return actions


def resize_rgb_no_crop(frame_bgr: np.ndarray, out_hw: int = 224) -> np.ndarray:
    rgb = frame_bgr[..., ::-1]
    rgb = cv2.resize(rgb, (out_hw, out_hw), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.uint8)


def nearest_indices(sorted_ts: np.ndarray, query_ts: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(sorted_ts, query_ts, side="left")
    idx0 = np.clip(idx - 1, 0, len(sorted_ts) - 1)
    idx1 = np.clip(idx, 0, len(sorted_ts) - 1)
    choose1 = np.abs(sorted_ts[idx1] - query_ts) < np.abs(sorted_ts[idx0] - query_ts)
    return np.where(choose1, idx1, idx0).astype(np.int64)


def read_frames_by_indices(video_path: Path, frame_indices: np.ndarray) -> Optional[List[np.ndarray]]:
    if frame_indices.size == 0: return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): return None
    frames: List[np.ndarray] = []
    for fidx in frame_indices.tolist():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    return frames if len(frames) == len(frame_indices) else None

# ==========================================
# 提取到 NPZ (Worker 阶段)
# ==========================================

def _extract_single_to_npz(data_path, out_npz, fps, traj_source, use_next, step1_cfg) -> Tuple[bool, str]:
    try:
        src = load_arm_sources(Path(data_path), traj_source)
        if src is None: return False, "missing_sources"
        step = max(1, int(SOURCE_CAMERA_FPS / fps))
        ts_df = src["timestamps"].iloc[::step].reset_index(drop=True)
        if ts_df.empty: return False, "empty_ts"
        
        t_arr = ts_df["timestamp"].to_numpy(dtype=np.float64)
        fidx_arr = ts_df["frame_index"].to_numpy(dtype=np.int64)
        traj_df = src["traj"].sort_values("timestamp").reset_index(drop=True)
        clamp_df = src["clamp"].sort_values("timestamp").reset_index(drop=True)
        
        traj_i = nearest_indices(traj_df["timestamp"].to_numpy(), t_arr)
        clamp_i = nearest_indices(clamp_df["timestamp"].to_numpy(), t_arr)
        pose_np = traj_df.loc[traj_i, ["Pos X", "Pos Y", "Pos Z", "Q_X", "Q_Y", "Q_Z", "Q_W"]].to_numpy()
        clamp_np = clamp_df.loc[clamp_i, "clamp"].to_numpy()
        
        frames_bgr = read_frames_by_indices(src["video_path"], fidx_arr)
        if frames_bgr is None: return False, "video_fail"
        
        T_base, max_g = build_T_base_to_local(step1_cfg), float(step1_cfg["max_gripper"])
        T_raw = len(frames_bgr)
        imgs = np.stack([resize_rgb_no_crop(f) for f in frames_bgr])
        states = np.stack([normalize_state_from_raw(pose_np[k], clamp_np[k], T_base, max_g) for k in range(T_raw)])

        # 过滤静止帧
        mask = filter_static_frames(states)
        num_rem = np.sum(~mask)
        states, imgs = states[mask], imgs[mask]
        actions = build_actions_from_states(states, use_next)

        np.savez_compressed(out_npz, kind="single", states=states, actions=actions, images=imgs, 
                           removed_info=np.array([num_rem, T_raw]))
        return True, "ok"
    except Exception as e: return False, f"Exception: {e}"


def _extract_dual_to_npz(left_path, right_path, out_npz, fps, traj_source, use_next, cfg_l, cfg_r) -> Tuple[bool, str]:
    try:
        l, r = load_arm_sources(Path(left_path), traj_source), load_arm_sources(Path(right_path), traj_source)
        if l is None or r is None: return False, "missing_sources"
        step = max(1, int(SOURCE_CAMERA_FPS / fps))
        m_ts = l["timestamps"].iloc[::step].reset_index(drop=True)
        t_m, fidx_l = m_ts["timestamp"].to_numpy(), m_ts["frame_index"].to_numpy()
        r_pick = nearest_indices(r["timestamps"]["timestamp"].to_numpy(), t_m)
        fidx_r, t_r = r["timestamps"]["frame_index"].to_numpy()[r_pick], r["timestamps"]["timestamp"].to_numpy()[r_pick]
        
        l_traj, r_traj = l["traj"].sort_values("timestamp"), r["traj"].sort_values("timestamp")
        lti, rti = nearest_indices(l_traj["timestamp"].to_numpy(), t_m), nearest_indices(r_traj["timestamp"].to_numpy(), t_r)
        l_pose, r_pose = l_traj.iloc[lti][["Pos X", "Pos Y", "Pos Z", "Q_X", "Q_Y", "Q_Z", "Q_W"]].to_numpy(), r_traj.iloc[rti][["Pos X", "Pos Y", "Pos Z", "Q_X", "Q_Y", "Q_Z", "Q_W"]].to_numpy()
        l_c = l["clamp"].iloc[nearest_indices(l["clamp"]["timestamp"].to_numpy(), t_m)]["clamp"].to_numpy()
        r_c = r["clamp"].iloc[nearest_indices(r["clamp"]["timestamp"].to_numpy(), t_r)]["clamp"].to_numpy()

        fr_l, fr_r = read_frames_by_indices(l["video_path"], fidx_l), read_frames_by_indices(r["video_path"], fidx_r)
        if fr_l is None or fr_r is None: return False, "video_fail"
        T_raw = min(len(fr_l), len(fr_r))
        s0 = np.stack([normalize_state_from_raw(l_pose[k], l_c[k], build_T_base_to_local(cfg_l), cfg_l["max_gripper"]) for k in range(T_raw)])
        s1 = np.stack([normalize_state_from_raw(r_pose[k], r_c[k], build_T_base_to_local(cfg_r), cfg_r["max_gripper"]) for k in range(T_raw)])
        imgs_l, imgs_r = np.stack([resize_rgb_no_crop(fr_l[k]) for k in range(T_raw)]), np.stack([resize_rgb_no_crop(fr_r[k]) for k in range(T_raw)])
        states = np.concatenate([s0, s1], axis=1).astype(np.float32)

        # 过滤静止帧
        mask = filter_static_frames(states)
        num_rem = np.sum(~mask)
        states, s0, s1, imgs_l, imgs_r = states[mask], s0[mask], s1[mask], imgs_l[mask], imgs_r[mask]
        actions = build_actions_from_states(states, use_next)

        np.savez_compressed(out_npz, kind="dual", s0=s0, s1=s1, states=states, actions=actions, 
                           img_l=imgs_l, img_r=imgs_r, removed_info=np.array([num_rem, T_raw]))
        return True, "ok"
    except Exception as e: return False, f"Exception: {e}"

# ==========================================
# 写入 LeRobot (Serial 阶段)
# ==========================================

def write_single_from_npz(dataset: LeRobotDataset, npz_path: Path, task: str) -> Tuple[int, int]:
    z = np.load(npz_path)
    s, a, img = z["states"], z["actions"], z["images"]
    for i in range(len(s)):
        dataset.add_frame({
            "task": task, "observation.state": torch.from_numpy(s[i]),
            "action": torch.from_numpy(a[i]), "robot_0_state": torch.from_numpy(s[i]),
            "observation.images.front": img[i],
        })
    dataset.save_episode()
    return int(z["removed_info"][0]), int(z["removed_info"][1])


def write_dual_from_npz(dataset: LeRobotDataset, npz_path: Path, task: str) -> Tuple[int, int]:
    z = np.load(npz_path)
    s0, s1, st, act, il, ir = z["s0"], z["s1"], z["states"], z["actions"], z["img_l"], z["img_r"]
    for i in range(len(st)):
        dataset.add_frame({
            "task": task, "observation.state": torch.from_numpy(st[i]),
            "action": torch.from_numpy(act[i]), "robot_0_state": torch.from_numpy(s0[i]),
            "robot_1_state": torch.from_numpy(s1[i]), 
            "observation.images.robot_0_image": il[i], "observation.images.robot_1_image": ir[i],
        })
    dataset.save_episode()
    return int(z["removed_info"][0]), int(z["removed_info"][1])


def create_empty_dataset(repo_id, fps, mode, bimanual, dataset_config):
    features = {}
    if not bimanual:
        features["observation.state"] = {"dtype": "float32", "shape": (8,), "names": STATE_NAMES_8}
        features["action"] = {"dtype": "float32", "shape": (8,), "names": STATE_NAMES_8}
        features["robot_0_state"] = {"dtype": "float32", "shape": (8,), "names": STATE_NAMES_8}
        features["observation.images.front"] = {"dtype": mode, "shape": (224, 224, 3), "names": ["height", "width", "channels"]}
    else:
        s16 = [f"robot_0_{n}" for n in STATE_NAMES_8] + [f"robot_1_{n}" for n in STATE_NAMES_8]
        features["observation.state"] = {"dtype": "float32", "shape": (16,), "names": s16}
        features["action"] = {"dtype": "float32", "shape": (16,), "names": s16}
        features["robot_0_state"] = {"dtype": "float32", "shape": (8,), "names": STATE_NAMES_8}
        features["robot_1_state"] = {"dtype": "float32", "shape": (8,), "names": STATE_NAMES_8}
        features["observation.images.robot_0_image"] = {"dtype": mode, "shape": (224, 224, 3), "names": ["height", "width", "channels"]}
        features["observation.images.robot_1_image"] = {"dtype": mode, "shape": (224, 224, 3), "names": ["height", "width", "channels"]}

    target = HF_LEROBOT_HOME / repo_id
    if target.exists(): shutil.rmtree(target)
    return LeRobotDataset.create(repo_id=repo_id, fps=fps, robot_type="fastumi", features=features, use_videos=(mode=="video"),
                                tolerance_s=dataset_config.tolerance_s, image_writer_processes=dataset_config.image_writer_processes,
                                image_writer_threads=dataset_config.image_writer_threads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--mode", type=str, default="image")
    parser.add_argument("--traj-source", type=str, default="merge")
    parser.add_argument("--next", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-inflight", type=int, default=16)
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--image-writer-processes", type=int, default=8)
    parser.add_argument("--image-writer-threads", type=int, default=8)
    args = parser.parse_args()

    sessions = find_all_sessions(args.raw_dir)
    valid = []
    layout = None
    for s in sessions:
        m, paths = detect_layout(s)
        if m != "invalid":
            valid.append((s, m, paths))
            if not layout: layout = m
    
    bimanual = (layout == "dual")
    tmp_dir = args.tmp_dir or (Path("/tmp") / f"fastumi_{args.repo_id.replace('/', '_')}")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    d_cfg = DatasetConfig(use_videos=(args.mode=="video"), image_writer_processes=args.image_writer_processes, image_writer_threads=args.image_writer_threads)
    dataset = create_empty_dataset(args.repo_id, args.fps, args.mode, bimanual, d_cfg)

    ready, next_write, ok_count = {}, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for idx, (s_p, m, p) in enumerate(valid):
            npz = tmp_dir / f"{idx:06d}.npz"
            if m == "single": f = ex.submit(_extract_single_to_npz, p["single"], npz, args.fps, args.traj_source, args.next, STEP1_CFG_LEFT)
            else: f = ex.submit(_extract_dual_to_npz, p["left"], p["right"], npz, args.fps, args.traj_source, args.next, STEP1_CFG_LEFT, STEP1_CFG_RIGHT)
            futs[f] = (idx, npz)
            if len(futs) >= args.max_inflight:
                done, _ = wait(futs.keys(), return_when=FIRST_COMPLETED)
                # 处理逻辑在下方统一处理，此处仅控制 inflight 数量

        pbar = tqdm.tqdm(total=len(valid), desc="Processing")
        # 统一等待所有任务并按序写入
        while futs or ready or next_write < len(valid):
            if futs:
                done, _ = wait(futs.keys(), return_when=FIRST_COMPLETED, timeout=0.1)
                for f in done:
                    idx, npz = futs.pop(f)
                    try: ok, msg = f.result()
                    except Exception as e: ok, msg = False, str(e)
                    ready[idx] = (ok, msg, npz)
                    pbar.update(1)

            while next_write in ready:
                ok2, msg2, npz2 = ready.pop(next_write)
                if ok2:
                    if not bimanual: rem, tot = write_single_from_npz(dataset, npz2, args.task)
                    else: rem, tot = write_dual_from_npz(dataset, npz2, args.task)
                    drop_rate = (rem / tot * 100) if tot > 0 else 0
                    tqdm.tqdm.write(f"[Episode {next_write}] Filtered {rem}/{tot} frames ({drop_rate:.1f}% static)")
                    ok_count += 1
                else: tqdm.tqdm.write(f"[Skip {next_write}] {msg2}")
                if npz2.exists(): npz2.unlink()
                next_write += 1
            
            if not futs and not ready and next_write < len(valid): break

    pbar.close()
    print(f"Finished. {ok_count}/{len(valid)} sessions converted.")

if __name__ == "__main__":
    main()