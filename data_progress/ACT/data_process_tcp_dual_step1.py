import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import cv2
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import argparse


ROBOT_CONFIGS = {
    'robot_0': {
        'base_x': 0.158,
        'base_y': 0.28,
        'base_z': 0.145,
        'base_euler_deg': [179.94725, -89.999981, 0.0] 
    },
    'robot_1': {
        # 请根据您的实际硬件修改此处数值，此处默认保持与 robot_0 逻辑一致
        'base_x': 0.158,
        'base_y': 0.28,
        'base_z': 0.145,
        'base_euler_deg': [179.94725, -89.999981, 0.0]
    }
}
MAX_GRIPPER = 88.0

def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local):
    """
    计算局部坐标系在基座坐标系下的位姿
    """
    rotation_local = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T_local = np.eye(4)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]

    # 旋转矩阵相乘
    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])

    # 位移相加 (基座原点 + 局部偏移)
    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]
    
    rotation_base = R.from_matrix(T_base_r)
    roll_base, pitch_base, yaw_base = rotation_base.as_euler('xyz', degrees=False) 
    qx_base, qy_base, qz_base, qw_base = rotation_base.as_quat()
    
    return x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, roll_base, pitch_base, yaw_base

def process_arm_group(f_in, f_out, robot_name):
    # 1. 准备路径
    input_qpos_path = f'{robot_name}/observations/qpos'
    input_img_path = f'{robot_name}/observations/images/front'
    
    # 检查输入是否存在
    if input_qpos_path not in f_in:
        return # 跳过不存在的手臂

    # 2. 获取该手臂的基座变换矩阵
    cfg = ROBOT_CONFIGS.get(robot_name, ROBOT_CONFIGS['robot_0'])
    base_roll, base_pitch, base_yaw = np.deg2rad(cfg['base_euler_deg'])
    
    rotation_base_to_local = R.from_euler('xyz', [base_roll, base_pitch, base_yaw]).as_matrix()
    T_base_to_local = np.eye(4)
    T_base_to_local[:3, :3] = rotation_base_to_local
    T_base_to_local[:3, 3] = [cfg['base_x'], cfg['base_y'], cfg['base_z']]
    qpos_data = f_in[input_qpos_path][:]
    
    # 4. 执行坐标变换 (处理前7维)
    normalized_qpos = np.copy(qpos_data[:, 0:7])

    for i in range(normalized_qpos.shape[0]):
        x, y, z, qx, qy, qz, qw = normalized_qpos[i, 0:7]

        x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, roll_base, pitch_base, yaw_base = transform_to_base_quat(
            x, y, z, qx, qy, qz, qw, T_base_to_local
        )
        
        normalized_qpos[i, 0:7] = [x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base]

    # 5. 执行夹爪归一化 (处理第8维)
    gripper_open_width = qpos_data[:, 7].astype(np.float32)
    gripper_open_width = np.clip(gripper_open_width, 0.0, MAX_GRIPPER)
    gripper_width = (gripper_open_width / MAX_GRIPPER).reshape(-1, 1) # 0->0.0, 88->1.0

    # 6. 组合数据
    normalized_qpos_with_gripper = np.concatenate((normalized_qpos, gripper_width), axis=1)
    normalized_action_with_gripper = np.copy(normalized_qpos_with_gripper)

    # 7. 写入 Output HDF5 结构
    if robot_name not in f_out:
        robot_group = f_out.create_group(robot_name)
    else:
        robot_group = f_out[robot_name]

    # 写入 Action
    robot_group.create_dataset('action', data=normalized_action_with_gripper)
    
    # 写入 Observations
    observations_group = robot_group.create_group('observations')
    observations_group.create_dataset('qpos', data=normalized_qpos_with_gripper)

    # 写入 Images (如果存在)
    if input_img_path in f_in:
        images_group = observations_group.create_group('images')
        
        src_img_dataset = f_in[input_img_path]
        max_timesteps = src_img_dataset.shape[0]
        cam_hight, cam_width = src_img_dataset.shape[1], src_img_dataset.shape[2]

        images_group.create_dataset(
            'front',
            (max_timesteps, cam_hight, cam_width, 3),
            dtype='uint8',
            chunks=(1, cam_hight, cam_width, 3),
            compression='gzip',
            compression_opts=4
        )
        images_group['front'][:] = src_img_dataset[:]

def normalize_and_save_hdf5(args):
    input_file, output_file = args

    try:
        with h5py.File(input_file, 'r') as f_in, h5py.File(output_file, 'w') as f_out:
            
            # 1. 复制根目录属性 (例如 sim=False)
            for key, value in f_in.attrs.items():
                f_out.attrs[key] = value

            # 2. 分别处理 Robot 0 和 Robot 1
            # 这确保了双臂的处理逻辑是完全并行的、一模一样的
            process_arm_group(f_in, f_out, 'robot_0')
            process_arm_group(f_in, f_out, 'robot_1')

        # print(f"Normalized data saved to: {output_file}")
    except Exception as e:
        print(f"Error processing {input_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize HDF5 trajectory data (Dual Arm).")
    parser.add_argument('--input_dir', type=str, help="Path to input directory.")
    parser.add_argument('--output_dir', type=str, help="Path to output directory.")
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

    print("开始并行处理 (双臂版本)...")
    num_processes = cpu_count()

    with Pool(num_processes) as pool:
        list(tqdm(pool.imap_unordered(normalize_and_save_hdf5, args_list),
                  total=len(args_list),
                  desc="Processing files"))

    print("所有文件处理完成。")