# extract_nuscenes.py  放在 E:\nuscenes\
from nuscenes.nuscenes import NuScenes
import numpy as np
import os, json
from scipy.io import savemat

nusc = NuScenes(version='v1.0-trainval',
                dataroot=r'E:\nuscenes\raw',
                verbose=True)

# 选一个场景（共700个，先用第0个测试）
scene = nusc.scene[0]
print("Scene name:", scene['name'])

# 提取该场景的所有关键帧
sample_token = scene['first_sample_token']

radar_data_all = []
ego_poses      = []
timestamps     = []

while sample_token:
    sample = nusc.get('sample', sample_token)
    
    # --- 读取雷达点云 ---
    radar_token = sample['data']['RADAR_FRONT']
    radar_sd    = nusc.get('sample_data', radar_token)
    radar_path  = os.path.join(r'E:\nuscenes\raw', radar_sd['filename'])
    
    # nuScenes 雷达是 .pcd 文件（二进制），用 nuscenes SDK 读
    from nuscenes.utils.data_classes import RadarPointCloud
    pc = RadarPointCloud.from_file(radar_path)
    # pc.points: (18, N) 每列一个点
    # 行0=x, 行1=y, 行2=z, 行8=vx_comp(补偿自运动后), 行9=vy_comp
    points_xy  = pc.points[[0,1,8,9], :].T  # (N,4): x,y,vx,vy
    radar_data_all.append(points_xy)
    
    # --- 读取自车位姿（GPS真值）---
    ep = nusc.get('ego_pose', radar_sd['ego_pose_token'])
    ego_poses.append([
        ep['translation'][0],   # x (东向)
        ep['translation'][1],   # y (北向)
        ep['rotation'][0],      # 四元数w
        ep['rotation'][3],      # 四元数z → 用来算yaw
    ])
    timestamps.append(radar_sd['timestamp'])  # 微秒
    
    sample_token = sample['next']

# 转成 numpy
ego_poses  = np.array(ego_poses)
timestamps = np.array(timestamps)

# 四元数 → yaw角（弧度）
import math
def quat_to_yaw(w, z):
    return 2 * math.atan2(z, w)

yaw_all = np.array([quat_to_yaw(r[2], r[3]) for r in ego_poses])

# 保存为 .mat（MATLAB直接可读）
savemat(r'E:\nuscenes\result\scene0_ego.mat', {
    'ego_poses':  ego_poses[:, :2],   # (N,2) x,y
    'yaw_all':    yaw_all,            # (N,)  rad
    'timestamps': timestamps,         # (N,)  us
})

# 雷达帧单独保存（cell array 用 struct array 代替）
for i, pts in enumerate(radar_data_all):
    savemat(rf'E:\nuscenes\result\radar_frame_{i:04d}.mat', {'points': pts})

print(f"Done! {len(radar_data_all)} frames saved.")