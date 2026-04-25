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
        'base_z': 0.135,
        'base_euler_deg': [179.94725, -89.999981, 0.0] 
    },
    'robot_1': {
        'base_x': 0.158,
        'base_y': 0.28,  
        'base_z': 0.135,
        'base_euler_deg': [179.94725, -89.999981, 0.0]
    }
}
MAX_GRIPPER = 85.0

def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local):
    """
    将局部坐标系下的位姿转换到基座坐标系
    """
    rotation_local = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T_local = np.eye(4)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]

    # 计算基座下的旋转
    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])

    # 计算基座下的位移
    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]
    
    rotation_base = R.from_matrix(T_base_r)
    qx_base, qy_base, qz_base, qw_base = rotation_base.as_quat()
    
    return x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base

def process_arm_group(f_in, f_out, robot_name):
    """
    处理单个手臂的数据：坐标变换 + 夹爪归一化 + 生成 Next-Step Action
    """
    # 1. 准备路径
    input_qpos_path = f'{robot_name}/observations/qpos'
    input_img_path = f'{robot_name}/observations/images/front'
    
    # 检查输入是否存在
    if input_qpos_path not in f_in:
        return 

    # 2. 获取变换矩阵
    cfg = ROBOT_CONFIGS.get(robot_name, ROBOT_CONFIGS['robot_0'])
    base_roll, base_pitch, base_yaw = np.deg2rad(cfg['base_euler_deg'])
    
    rotation_base_to_local = R.from_euler('xyz', [base_roll, base_pitch, base_yaw]).as_matrix()
    T_base_to_local = np.eye(4)
    T_base_to_local[:3, :3] = rotation_base_to_local
    T_base_to_local[:3, 3] = [cfg['base_x'], cfg['base_y'], cfg['base_z']]

    # action_data = f_in[f'{robot_name}/action'][:] # 原始 action 不再使用，仅读取 qpos
    qpos_data = f_in[input_qpos_path][:]

    # 4. 坐标变换 (处理前7维 Pose)
    normalized_qpos = np.copy(qpos_data[:, 0:7])

    for i in range(normalized_qpos.shape[0]):
        x, y, z, qx, qy, qz, qw = normalized_qpos[i, 0:7]

        x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base = transform_to_base_quat(
            x, y, z, qx, qy, qz, qw, T_base_to_local
        )
        
        normalized_qpos[i, 0:7] = [x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base]

    # 5. 夹爪归一化 (处理第8维)
    gripper_open_width = qpos_data[:, 7].astype(np.float32)
    gripper_open_width = np.clip(gripper_open_width, 0.0, MAX_GRIPPER)
    gripper_width = (gripper_open_width / MAX_GRIPPER).reshape(-1, 1) # 0->0.0, 88->1.0

    # 6. 组合得到最终的 State (8维: x,y,z,qx,qy,qz,qw,gripper)
    normalized_qpos_with_gripper = np.concatenate((normalized_qpos, gripper_width), axis=1)

    # 7. ==================== 生成 Next-Step Action ====================
    # 逻辑：Action[t] = State[t+1]，最后一帧重复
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
    # ================================================================

    # 8. 写入 Output HDF5
    if robot_name not in f_out:
        robot_group = f_out.create_group(robot_name)
    else:
        robot_group = f_out[robot_name]

    # 写入 Action (Next-Step State)
    robot_group.create_dataset('action', data=normalized_action_with_gripper)

    # 写入 Observations
    observations_group = robot_group.create_group('observations')
    observations_group.create_dataset('qpos', data=normalized_qpos_with_gripper)

    # 写入 Images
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
            process_arm_group(f_in, f_out, 'robot_0')
            process_arm_group(f_in, f_out, 'robot_1')

        # print(f"Normalized data saved to: {output_file}")
    except Exception as e:
        print(f"Error processing {input_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize HDF5 trajectory data (Dual Arm + NextStep Action).")
    parser.add_argument('--input_dir', type=str, required=True, help="Path to input directory.")
    parser.add_argument('--output_dir', type=str, required=True, help="Path to output directory.")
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

    print("开始并行处理 (双臂 + NextStep Action)...")
    # 可以根据机器性能调整核心数
    num_processes = 50 

    with Pool(num_processes) as pool:
        list(tqdm(pool.imap_unordered(normalize_and_save_hdf5, args_list),
                  total=len(args_list),
                  desc="Processing files"))

    print("所有文件处理完成。")