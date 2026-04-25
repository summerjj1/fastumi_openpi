#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_lerobot_v21_to_v30_local.py

Convert a LOCAL LeRobot dataset directory from codebase_version v2.1 -> v3.0 layout.

What it does (in place or copy):
- Reads legacy v2.1 layout:
    info.json
    tasks.jsonl
    episodes.jsonl
    episodes_stats.jsonl (required)
    data/chunk-xxx/episode_XXXXXX.parquet
    videos/chunk-xxx/<video_key>/episode_XXXXXX.mp4   (optional)
- Writes v3.0 layout:
    meta/info.json
    meta/tasks/chunk-000/file_000.parquet
    meta/episodes/chunk-000/episodes_000.parquet
    meta/stats.json
    data/chunk-000/file_000.parquet ...
    videos/<video_key>/chunk-000/file_000.mp4 ...

It uses official LeRobot v3 dataset utils for writing.

Requirements (MUST be in a LeRobot v3 environment):
- lerobot.datasets.compute_stats, lerobot.datasets.utils, lerobot.datasets.video_utils
- datasets, pyarrow, pandas, jsonlines
- ffmpeg installed if you have videos to concatenate

Usage:
# convert one dataset
python /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/dataprocess_new/convertv21_to_v30.py \
  --load-path /mnt/shared-storage-user/zhaxizhuoma/fastumi_data/lerobot_home/fastumi/double-Flower \
  --save-path /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/lerobot_home/fastumi/double-Flower

# convert in-place (DANGEROUS, will backup old directory)
python convert_lerobot_v21_to_v30_local.py \
  --load-path /path/to/v21_dataset \
  --inplace

# batch convert: find v2.1 datasets under root
python convert_lerobot_v21_to_v30_local.py \
  --batch-root /path/to/v21_root \
  --batch-out-root /path/to/v30_root \
  --workers 4
"""

import argparse
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import tqdm
import jsonlines
import pandas as pd

# --- LeRobot v3 imports (must exist) ---
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_PATH,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
    cast_stats_to_numpy,
    flatten_dict,
    get_file_size_in_mb,
    get_parquet_file_size_in_mb,
    get_parquet_num_frames,
    load_info,
    update_chunk_file_indices,
    write_episodes,
    write_info,
    write_stats,
    write_tasks,
)
from lerobot.datasets.video_utils import concatenate_video_files, get_video_duration_in_s

# Optional heavy deps used by concat_data_files()
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Image, Dataset


V21 = "v2.1"
V30 = "v3.0"


# -----------------------------
# helpers
# -----------------------------
def load_jsonlines(fpath: Path) -> List[Any]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def legacy_load_episodes(local_dir: Path) -> Dict[int, dict]:
    episodes = load_jsonlines(local_dir / LEGACY_EPISODES_PATH)
    return {item["episode_index"]: item for item in sorted(episodes, key=lambda x: x["episode_index"])}


def legacy_load_episodes_stats(local_dir: Path) -> Dict[int, dict]:
    fpath = local_dir / LEGACY_EPISODES_STATS_PATH
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {LEGACY_EPISODES_STATS_PATH} in {local_dir}. "
            f"LeRobot v2.1 conversion requires it."
        )
    episodes_stats = load_jsonlines(fpath)
    return {
        item["episode_index"]: cast_stats_to_numpy(item["stats"])
        for item in sorted(episodes_stats, key=lambda x: x["episode_index"])
    }


def legacy_load_tasks(local_dir: Path) -> Tuple[Dict[int, str], Dict[str, int]]:
    tasks = load_jsonlines(local_dir / LEGACY_TASKS_PATH)
    tasks = {item["task_index"]: item["task"] for item in sorted(tasks, key=lambda x: x["task_index"])}
    task_to_task_index = {task: task_index for task_index, task in tasks.items()}
    return tasks, task_to_task_index


def validate_local_dataset_version(local_path: Path) -> None:
    info = load_info(local_path)
    dataset_version = info.get("codebase_version", "unknown")
    if dataset_version != V21:
        raise ValueError(
            f"Dataset at {local_path} has codebase_version='{dataset_version}', expected '{V21}'."
        )


def get_video_keys(root: Path) -> List[str]:
    info = load_info(root)
    features = info["features"]
    return sorted([key for key, ft in features.items() if ft["dtype"] == "video"])


def get_image_keys(root: Path) -> List[str]:
    info = load_info(root)
    features = info["features"]
    return sorted([key for key, ft in features.items() if ft["dtype"] == "image"])


# -----------------------------
# conversion core
# -----------------------------
def convert_tasks(root: Path, new_root: Path) -> None:
    tasks, _ = legacy_load_tasks(root)
    df_tasks = pd.DataFrame({"task_index": list(tasks.keys())}, index=list(tasks.values()))
    write_tasks(df_tasks, new_root)


def concat_data_files(paths_to_cat: List[Path], new_root: Path, chunk_idx: int, file_idx: int, image_keys: List[str]) -> None:
    # 1) read all episode parquet tables
    tables = [pq.read_table(str(p)) for p in paths_to_cat]
    # 2) concatenate
    table = pa.concat_tables(tables, promote=True)
    # 3) rebuild HF features to mark image cols as Image()
    features = Features.from_arrow_schema(table.schema)
    for key in image_keys:
        features[key] = Image()
    arrow_schema = features.arrow_schema

    out_path = new_root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.cast(arrow_schema), str(out_path))


def convert_data(root: Path, new_root: Path, data_file_size_in_mb: int) -> List[dict]:
    data_dir = root / "data"
    ep_paths = sorted(data_dir.glob("*/*.parquet"))  # v2.1: data/chunk-xxx/episode_XXXX.parquet
    image_keys = get_image_keys(root)

    ep_idx = 0
    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0.0
    num_frames = 0
    paths_to_cat: List[Path] = []
    episodes_metadata: List[dict] = []

    for ep_path in tqdm.tqdm(ep_paths, desc="convert data files"):
        ep_size_in_mb = float(get_parquet_file_size_in_mb(ep_path))
        ep_num_frames = int(get_parquet_num_frames(ep_path))

        episodes_metadata.append({
            "episode_index": ep_idx,
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": num_frames,
            "dataset_to_index": num_frames + ep_num_frames,
        })

        size_in_mb += ep_size_in_mb
        num_frames += ep_num_frames
        paths_to_cat.append(ep_path)
        ep_idx += 1

        if size_in_mb < data_file_size_in_mb:
            continue

        # flush current file
        if paths_to_cat:
            concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys)
        # reset
        size_in_mb = 0.0
        paths_to_cat = []
        chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)

    # flush remainder
    if paths_to_cat:
        concat_data_files(paths_to_cat, new_root, chunk_idx, file_idx, image_keys)

    return episodes_metadata


def convert_videos_of_camera(root: Path, new_root: Path, video_key: str, video_file_size_in_mb: int) -> List[dict]:
    videos_dir = root / "videos"
    # v2.1 old: videos/chunk-xxx/<video_key>/episode_XXXXXX.mp4
    ep_paths = sorted(videos_dir.glob(f"*/{video_key}/*.mp4"))

    ep_idx = 0
    chunk_idx = 0
    file_idx = 0
    size_in_mb = 0.0
    duration_in_s = 0.0
    paths_to_cat: List[Path] = []
    episodes_metadata: List[dict] = []

    for ep_path in tqdm.tqdm(ep_paths, desc=f"convert videos of {video_key}"):
        ep_size_in_mb = float(get_file_size_in_mb(ep_path))
        ep_duration_in_s = float(get_video_duration_in_s(ep_path))

        # would exceed: flush current file before adding new episode
        if size_in_mb + ep_size_in_mb >= video_file_size_in_mb and len(paths_to_cat) > 0:
            out_path = new_root / DEFAULT_VIDEO_PATH.format(video_key=video_key, chunk_index=chunk_idx, file_index=file_idx)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            concatenate_video_files([str(p) for p in paths_to_cat], str(out_path))

            for i in range(len(paths_to_cat)):
                past_ep_idx = ep_idx - len(paths_to_cat) + i
                episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
                episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

            chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, DEFAULT_CHUNK_SIZE)
            size_in_mb = 0.0
            duration_in_s = 0.0
            paths_to_cat = []

        episodes_metadata.append({
            "episode_index": ep_idx,
            f"videos/{video_key}/chunk_index": chunk_idx,
            f"videos/{video_key}/file_index": file_idx,
            f"videos/{video_key}/from_timestamp": duration_in_s,
            f"videos/{video_key}/to_timestamp": duration_in_s + ep_duration_in_s,
        })

        paths_to_cat.append(ep_path)
        size_in_mb += ep_size_in_mb
        duration_in_s += ep_duration_in_s
        ep_idx += 1

    if paths_to_cat:
        out_path = new_root / DEFAULT_VIDEO_PATH.format(video_key=video_key, chunk_index=chunk_idx, file_index=file_idx)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        concatenate_video_files([str(p) for p in paths_to_cat], str(out_path))

        for i in range(len(paths_to_cat)):
            past_ep_idx = ep_idx - len(paths_to_cat) + i
            episodes_metadata[past_ep_idx][f"videos/{video_key}/chunk_index"] = chunk_idx
            episodes_metadata[past_ep_idx][f"videos/{video_key}/file_index"] = file_idx

    return episodes_metadata


def convert_videos(root: Path, new_root: Path, video_file_size_in_mb: int) -> Optional[List[dict]]:
    video_keys = get_video_keys(root)
    if len(video_keys) == 0:
        return None

    eps_metadata_per_cam = [convert_videos_of_camera(root, new_root, k, video_file_size_in_mb) for k in video_keys]
    num_eps_per_cam = [len(m) for m in eps_metadata_per_cam]
    if len(set(num_eps_per_cam)) != 1:
        raise ValueError(f"All cameras don't have same #episodes: {num_eps_per_cam}")

    num_cameras = len(video_keys)
    num_episodes = num_eps_per_cam[0]
    episodes_metadata: List[dict] = []

    for ep_idx in range(num_episodes):
        ep_ids = [eps_metadata_per_cam[cam_i][ep_idx]["episode_index"] for cam_i in range(num_cameras)] + [ep_idx]
        if len(set(ep_ids)) != 1:
            raise ValueError(f"Episode indices mismatch across cams: {ep_ids}")

        ep_dict = {"episode_index": ep_idx}
        for cam_i in range(num_cameras):
            ep_dict.update(eps_metadata_per_cam[cam_i][ep_idx])
        episodes_metadata.append(ep_dict)

    return episodes_metadata


def generate_episode_metadata_dict(
    episodes_legacy_metadata: Dict[int, dict],
    episodes_metadata: List[dict],
    episodes_stats: Dict[int, dict],
    episodes_videos: Optional[List[dict]] = None,
):
    num_episodes = len(episodes_metadata)
    legacy_vals = list(episodes_legacy_metadata.values())
    stats_vals = list(episodes_stats.values())
    stats_keys = list(episodes_stats.keys())

    for i in range(num_episodes):
        ep_legacy = legacy_vals[i]
        ep_meta = episodes_metadata[i]
        ep_stats = stats_vals[i]

        ids = {ep_legacy["episode_index"], ep_meta["episode_index"], stats_keys[i]}
        if episodes_videos is None:
            ep_video = {}
        else:
            ep_video = episodes_videos[i]
            ids.add(ep_video["episode_index"])
        if len(ids) != 1:
            raise ValueError(f"Episode count mismatch: {ids}")

        ep_dict = {**ep_meta, **ep_video, **ep_legacy, **flatten_dict({"stats": ep_stats})}
        ep_dict["meta/episodes/chunk_index"] = 0
        ep_dict["meta/episodes/file_index"] = 0
        yield ep_dict


def convert_episodes_metadata(root: Path, new_root: Path, episodes_metadata: List[dict], episodes_video_metadata: Optional[List[dict]]) -> None:
    episodes_legacy_metadata = legacy_load_episodes(root)
    episodes_stats = legacy_load_episodes_stats(root)

    num_eps_set = {len(episodes_legacy_metadata), len(episodes_metadata)}
    if episodes_video_metadata is not None:
        num_eps_set.add(len(episodes_video_metadata))
    if len(num_eps_set) != 1:
        raise ValueError(f"Episode number mismatch: {num_eps_set}")

    ds_episodes = Dataset.from_generator(
        lambda: generate_episode_metadata_dict(episodes_legacy_metadata, episodes_metadata, episodes_stats, episodes_video_metadata)
    )
    write_episodes(ds_episodes, new_root)

    stats = aggregate_stats(list(episodes_stats.values()))
    write_stats(stats, new_root)


def convert_info(root: Path, new_root: Path, data_file_size_in_mb: int, video_file_size_in_mb: int) -> None:
    info = load_info(root)
    info["codebase_version"] = V30
    info.pop("total_chunks", None)
    info.pop("total_videos", None)
    info["data_files_size_in_mb"] = data_file_size_in_mb
    info["video_files_size_in_mb"] = video_file_size_in_mb
    info["data_path"] = DEFAULT_DATA_PATH
    info["video_path"] = DEFAULT_VIDEO_PATH if info.get("video_path", None) is not None else None
    info["fps"] = int(info["fps"])
    for key in info["features"]:
        if info["features"][key]["dtype"] == "video":
            continue
        info["features"][key]["fps"] = info["fps"]
    write_info(info, new_root)


def convert_one_dataset(
    load_path: Path,
    save_path: Path,
    data_file_size_in_mb: int,
    video_file_size_in_mb: int,
    overwrite: bool,
) -> bool:
    """
    Returns True if converted, False if skipped.
    """
    validate_local_dataset_version(load_path)

    if save_path.exists():
        if overwrite:
            shutil.rmtree(save_path)
        else:
            logging.info(f"[Skip] Exists: {save_path}")
            return False

    save_path.mkdir(parents=True, exist_ok=True)

    tmp_root = save_path.parent / (save_path.name + "__tmp")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        convert_info(load_path, tmp_root, data_file_size_in_mb, video_file_size_in_mb)
        convert_tasks(load_path, tmp_root)
        eps_meta = convert_data(load_path, tmp_root, data_file_size_in_mb)
        eps_vid_meta = convert_videos(load_path, tmp_root, video_file_size_in_mb)
        convert_episodes_metadata(load_path, tmp_root, eps_meta, eps_vid_meta)
    except Exception as e:
        logging.exception(f"[Fail] {load_path} -> {save_path}: {e}")
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        return False

    # atomically move tmp to final
    if save_path.exists():
        shutil.rmtree(save_path)
    shutil.move(str(tmp_root), str(save_path))
    return True


def is_lerobot_dataset_dir(p: Path) -> bool:
    # v2: info.json
    if (p / "info.json").exists():
        return True
    # v3: meta/info.json
    if (p / "meta" / "info.json").exists():
        return True
    return False


def read_codebase_version(p: Path) -> str:
    info_path = p / "info.json"
    if not info_path.exists():
        info_path = p / "meta" / "info.json"
    if not info_path.exists():
        return "unknown"
    try:
        import json
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        return str(info.get("codebase_version", "unknown"))
    except Exception:
        return "unknown"


def find_v21_datasets(batch_root: Path) -> List[Path]:
    out = []
    for r, dirs, files in os.walk(batch_root):
        if "info.json" in files:
            out.append(Path(r))
    out.sort()
    # filter only v2.1
    v21 = []
    for p in out:
        try:
            if read_codebase_version(p) == V21:
                v21.append(p)
        except Exception:
            continue
    return v21


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--load-path", type=Path, default=None, help="Single dataset v2.1 directory")
    g.add_argument("--batch-root", type=Path, default=None, help="Scan v2.1 datasets under this root")

    ap.add_argument("--save-path", type=Path, default=None, help="Output dataset dir (for single dataset mode)")
    ap.add_argument("--batch-out-root", type=Path, default=None, help="Output root for batch mode (mirror structure)")

    ap.add_argument("--inplace", action="store_true", help="Convert in place (single dataset mode only)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    ap.add_argument("--data-file-size-in-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_IN_MB)
    ap.add_argument("--video-file-size-in-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    ap.add_argument("--start-ratio", type=float, default=0.0)
    ap.add_argument("--end-ratio", type=float, default=1.0)

    args = ap.parse_args()

    if args.load_path is not None:
        load_path: Path = args.load_path

        if args.inplace:
            # inplace: backup then rewrite
            backup = load_path.parent / (load_path.name + "__v21_backup")
            if backup.exists():
                shutil.rmtree(backup)
            shutil.copytree(load_path, backup)
            save_path = load_path  # write to same path
        else:
            if args.save_path is None:
                raise ValueError("--save-path is required in single dataset mode unless --inplace")
            save_path = args.save_path

        converted = convert_one_dataset(
            load_path=load_path,
            save_path=save_path,
            data_file_size_in_mb=args.data_file_size_in_mb,
            video_file_size_in_mb=args.video_file_size_in_mb,
            overwrite=args.overwrite or args.inplace,
        )
        logging.info(f"[Done] converted={converted} load={load_path} save={save_path}")
        return

    # batch mode
    batch_root: Path = args.batch_root
    if args.batch_out_root is None:
        raise ValueError("--batch-out-root is required for batch mode")
    out_root: Path = args.batch_out_root

    datasets = find_v21_datasets(batch_root)
    if not datasets:
        logging.info(f"No v2.1 datasets found under: {batch_root}")
        return

    n = len(datasets)
    s = int(n * float(args.start_ratio))
    e = int(n * float(args.end_ratio))
    e = min(n, max(s, e))
    datasets = datasets[s:e]

    logging.info(f"[Batch] Found {n} v2.1 datasets, converting slice [{s}:{e}] => {len(datasets)} datasets")

    ok = 0
    for p in tqdm.tqdm(datasets, desc="convert datasets"):
        rel = p.relative_to(batch_root)
        save_path = out_root / rel
        try:
            converted = convert_one_dataset(
                load_path=p,
                save_path=save_path,
                data_file_size_in_mb=args.data_file_size_in_mb,
                video_file_size_in_mb=args.video_file_size_in_mb,
                overwrite=args.overwrite,
            )
            if converted:
                ok += 1
        except Exception as ex:
            logging.exception(f"[Fail] {p}: {ex}")
            continue

    logging.info(f"[BatchDone] converted={ok}/{len(datasets)} out_root={out_root}")


if __name__ == "__main__":
    main()
