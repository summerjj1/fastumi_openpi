'''
python /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/fastumi/dp_data_process_step1_pronext.py \
    --input_dir /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/FastUMI/organize/hdf5_merge \
    --output_dir /mnt/shared-storage-user/internvla/Users/zhaxizhuoma/data/FastUMI/organize/hdf5_merge_step1_next

'''

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import cv2
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings
import argparse

def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local):
    rotation_local = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T_local = np.eye(4)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]

    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])

    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]
    rotation_base = R.from_matrix(T_base_r)
    roll_base, pitch_base, yaw_base = rotation_base.as_euler('xyz', degrees=False)
    qx_base, qy_base, qz_base, qw_base = rotation_base.as_quat()
    return x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, roll_base, pitch_base, yaw_base

def normalize_and_save_hdf5(args):
    input_file, output_file = args
    # 基座坐标系下局部坐标系的原点位姿
    base_x, base_y, base_z = 0.158, 0.28, 0.135
    base_roll, base_pitch, base_yaw = np.deg2rad([179.94725, -89.999981, 0.0])

    rotation_base_to_local = R.from_euler('xyz', [base_roll, base_pitch, base_yaw]).as_matrix()
    T_base_to_local = np.eye(4)
    T_base_to_local[:3, :3] = rotation_base_to_local
    T_base_to_local[:3, 3] = [base_x, base_y, base_z]

    with h5py.File(input_file, 'r') as f_in:
        action_data = f_in['action'][:]              # 读出来但不再使用，只是保持结构
        qpos_data = f_in['observations/qpos'][:]

        initial_action = action_data[0, :]
        initial_qpos = qpos_data[0, :]

        normalized_qpos = np.copy(qpos_data[:, 0:7])

        for i in range(normalized_qpos.shape[0]):
            x, y, z, qx, qy, qz, qw = normalized_qpos[i, 0:7]

            x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, roll_base, pitch_base, yaw_base = transform_to_base_quat(
                x, y, z, qx, qy, qz, qw, T_base_to_local
            )
            ori = R.from_quat([qx_base, qy_base, qz_base, qw_base]).as_matrix()

            pos = np.array([x_base, y_base, z_base])

            x_base, y_base, z_base = pos

            normalized_qpos[i, 0:7] = [x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base]

        MAX_GRIPPER = 85.0
        gripper_open_width = qpos_data[:, 7].astype(np.float32)   # 直接读取
        gripper_open_width = np.clip(gripper_open_width, 0.0, MAX_GRIPPER)
        gripper_width = (gripper_open_width / MAX_GRIPPER).reshape(-1, 1)  # 0->0.0, 85->1.0

        # 组合到 qpos 的最后一维：state_t = [x,y,z,q,gripper] 共 8 维
        normalized_qpos_with_gripper = np.concatenate((normalized_qpos, gripper_width), axis=1)

        # ==================== 关键修改开始 ====================
        # 让 action_t = state_{t+1}，最后一帧重复
        T = normalized_qpos_with_gripper.shape[0]
        normalized_action_with_gripper = np.zeros_like(normalized_qpos_with_gripper)

        if T > 1:
            # 前 T-1 帧的 action 是下一帧的 state
            normalized_action_with_gripper[:-1] = normalized_qpos_with_gripper[1:]
            # 最后一帧的 action 重复最后一帧 state
            normalized_action_with_gripper[-1] = normalized_qpos_with_gripper[-1]
        else:
            # 只有一帧时，直接用自己
            normalized_action_with_gripper[0] = normalized_qpos_with_gripper[0]
        # ==================== 关键修改结束 ====================

        with h5py.File(output_file, 'w') as f_out:
            f_out.create_dataset('action', data=normalized_action_with_gripper)
            observations_group = f_out.create_group('observations')
            images_group = observations_group.create_group('images')

            max_timesteps = f_in['observations/images/front'].shape[0]
            cam_hight, cam_width = f_in['observations/images/front'].shape[1], f_in['observations/images/front'].shape[2]

            images_group.create_dataset(
                'front',
                (max_timesteps, cam_hight, cam_width, 3),
                dtype='uint8',
                chunks=(1, cam_hight, cam_width, 3),
                compression='gzip',
                compression_opts=4
            )
            images_group['front'][:] = f_in['observations/images/front'][:]

            # 写入带归一化夹爪维度的 qpos（state）
            observations_group.create_dataset('qpos', data=normalized_qpos_with_gripper)

            print(f"Normalized data saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize HDF5 trajectory data and transform coordinates.")
    parser.add_argument('--input_dir', type=str, help="Path to the directory containing input HDF5 files.")
    parser.add_argument('--output_dir', type=str, help="Path to the directory where processed HDF5 files will be saved.")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    file_list = [filename for filename in os.listdir(input_dir) if filename.endswith('.hdf5')]

    args_list = []
    for filename in file_list:
        input_file = os.path.join(input_dir, filename)
        output_file = os.path.join(output_dir, filename)
        args_list.append((input_file, output_file))

    print("开始并行处理...")
    num_processes = 50

    with Pool(num_processes) as pool:
        list(tqdm(pool.imap_unordered(normalize_and_save_hdf5, args_list),
                  total=len(args_list),
                  desc="Processing files"))

    print("所有文件处理完成。")
