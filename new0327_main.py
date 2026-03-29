"""new0327_main.py — nuScenes 场景 SLAM 主流程

使用方式::

    python new0327_main.py \\
        --scene_dir      "E:\\path\\to\\converted_scene" \\
        --matlab_code_dir "E:\\nuscenes" \\
        --result_dir     "E:\\path\\to\\results"

功能流程
--------
1. 从 ``scene_dir`` 读取由 ``extract_nuscenes.py`` 转换好的 ``.mat`` 文件
   （``scene0_ego.mat`` 与 ``radar_frame_XXXX.mat``）。
2. 启动 MATLAB 引擎，将 ``matlab_code_dir`` 加入 MATLAB 搜索路径。
3. 逐帧调用 ``estimEgoMotion`` 估计自车速度和角速度。
4. 调用 ``run_ekf_odometry`` 融合雷达里程计与 IMU 角速度，输出 EKF 轨迹。
5. 将估计轨迹和中间结果保存到 ``result_dir``（``.mat`` + ``.csv``）。
"""

import argparse
import glob
import os
import sys

import numpy as np
from scipy.io import loadmat, savemat


# ---------------------------------------------------------------------------
# 命令行解析
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "nuScenes 场景 SLAM 主流程：加载 extract_nuscenes.py 转换后的场景数据，"
            "通过 MATLAB 引擎运行自车运动估计和 EKF 里程计，并将结果保存到指定目录。"
        )
    )
    parser.add_argument(
        "--scene_dir",
        required=True,
        help=(
            "由 extract_nuscenes.py 生成的场景数据目录，"
            "需包含 scene0_ego.mat 和 radar_frame_XXXX.mat 文件。"
        ),
    )
    parser.add_argument(
        "--matlab_code_dir",
        required=True,
        help=(
            "MATLAB 代码目录（含 estimEgoMotion.m、run_ekf_odometry.m 等），"
            "会被添加到 MATLAB 路径。"
        ),
    )
    parser.add_argument(
        "--result_dir",
        required=True,
        help="结果输出目录，用于保存估计轨迹（slam_result.mat 和 trajectory.csv）。",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def load_scene_data(scene_dir):
    """从 ``scene_dir`` 加载 ego 位姿和雷达逐帧点云。

    Parameters
    ----------
    scene_dir : str
        由 extract_nuscenes.py 生成的目录路径。

    Returns
    -------
    ego_poses : np.ndarray, shape (N, 2)
        每帧 ego 位置 [x_east, y_north]（米）。
    yaw_all : np.ndarray, shape (N,)
        每帧 ego 朝向（弧度）。
    timestamps : np.ndarray, shape (N,)
        每帧时间戳（微秒）。
    radar_frames : list of np.ndarray
        长度为 N，每个元素形状为 (M_i, 4)，列为 [x, y, vx_comp, vy_comp]。
    """
    ego_path = os.path.join(scene_dir, "scene0_ego.mat")
    if not os.path.exists(ego_path):
        raise FileNotFoundError(f"未找到 ego 位姿文件: {ego_path}")

    ego_mat = loadmat(ego_path)
    ego_poses = np.asarray(ego_mat["ego_poses"], dtype=np.float64)   # (N, 2)
    yaw_all = np.asarray(ego_mat["yaw_all"], dtype=np.float64).ravel()  # (N,)
    timestamps = np.asarray(ego_mat["timestamps"], dtype=np.float64).ravel()  # (N,)

    pattern = os.path.join(scene_dir, "radar_frame_*.mat")
    frame_files = sorted(glob.glob(pattern))
    if not frame_files:
        raise FileNotFoundError(
            f"未在 {scene_dir} 中找到 radar_frame_XXXX.mat 文件。\n"
            "请先运行 extract_nuscenes.py 生成场景数据。"
        )

    radar_frames = []
    for fpath in frame_files:
        mat = loadmat(fpath)
        radar_frames.append(np.asarray(mat["points"], dtype=np.float64))  # (M, 4)

    print(
        f"[加载] ego 帧数={len(yaw_all)}, 雷达帧数={len(radar_frames)}, "
        f"时长={float(timestamps[-1] - timestamps[0]) * 1e-6:.1f}s"
    )
    return ego_poses, yaw_all, timestamps, radar_frames


# ---------------------------------------------------------------------------
# 点云格式转换
# ---------------------------------------------------------------------------

def nuscenes_pts_to_radar_format(pts_nuscenes):
    """将 nuScenes 雷达点格式转换为 estimEgoMotion 所需的 4 列格式。

    nuScenes 点云列：[x, y, vx_comp, vy_comp]
    estimEgoMotion 输入列：[x, y, z, doppler_v]

    Parameters
    ----------
    pts_nuscenes : np.ndarray, shape (M, 4)

    Returns
    -------
    pts_radar : np.ndarray, shape (M, 4)
        列为 [x, y, z=0, doppler_v]。
    """
    M = pts_nuscenes.shape[0]
    pts_radar = np.zeros((M, 4), dtype=np.float64)
    pts_radar[:, 0] = pts_nuscenes[:, 0]   # x
    pts_radar[:, 1] = pts_nuscenes[:, 1]   # y
    pts_radar[:, 2] = 0.0                   # z（前视雷达近似为平面）

    # 径向速度（Doppler）近似：将补偿后的 vx/vy 投影到径向方向
    x = pts_nuscenes[:, 0]
    y = pts_nuscenes[:, 1]
    vx = pts_nuscenes[:, 2]
    vy = pts_nuscenes[:, 3]
    r_xy = np.sqrt(x ** 2 + y ** 2) + 1e-9
    # doppler_v = -(vx*x + vy*y) / r_xy  （负号：速度朝传感器为负）
    pts_radar[:, 3] = -(vx * x + vy * y) / r_xy

    return pts_radar


# ---------------------------------------------------------------------------
# MATLAB 管道
# ---------------------------------------------------------------------------

def run_matlab_pipeline(radar_frames, ego_poses, yaw_all, timestamps, matlab_code_dir):
    """启动 MATLAB 引擎，逐帧估计自车运动，再运行 EKF 里程计。

    Parameters
    ----------
    radar_frames : list of np.ndarray
    ego_poses : np.ndarray, shape (N, 2)
    yaw_all : np.ndarray, shape (N,)
    timestamps : np.ndarray, shape (N,)
    matlab_code_dir : str

    Returns
    -------
    ego_motion : np.ndarray, shape (N, 4)
        每帧 [v, vx_r, vy_r, gz_radar]。
    x_est : np.ndarray, shape (N, 4)
        EKF 估计状态 [x, y, theta, gz]。
    """
    try:
        import matlab
        import matlab.engine
    except ImportError:
        raise ImportError(
            "未找到 matlab.engine 模块。\n"
            "请在 MATLAB 安装目录的 extern/engines/python/ 下运行:\n"
            "    python setup.py install"
        )

    print("[MATLAB] 正在启动 MATLAB 引擎，请稍候...")
    eng = matlab.engine.start_matlab()
    eng.addpath(matlab_code_dir, nargout=0)
    print(f"[MATLAB] 已将 '{matlab_code_dir}' 加入 MATLAB 路径。")

    N = min(len(radar_frames), len(yaw_all))

    # 构造 MATLAB sensorParams struct（对应 Utils.m SensorParams）
    sp = eng.struct(
        "radar_f", matlab.double([0.0066, -0.4350, 0.8820, 0.70]),
        "dt",      matlab.double([0.1]),
    )

    ego_motion_list = []
    prev_v  = 0.0
    prev_gz = 0.0

    print(f"[估计] 共 {N} 帧，逐帧调用 estimEgoMotion ...")
    for k in range(N):
        pts_raw = radar_frames[k]
        if pts_raw.shape[0] < 3:
            ego_motion_list.append([prev_v, 0.0, prev_v, prev_gz])
            continue

        pts = nuscenes_pts_to_radar_format(pts_raw)
        pts_ml = matlab.double(pts.tolist())
        w_ml   = matlab.double([[1.0]] * pts.shape[0])

        try:
            v, gz, _flg, _pts_in, _data_in, _model, vx_r, vy_r = eng.estimEgoMotion(
                pts_ml,
                w_ml,
                sp,
                matlab.double([float(k + 1)]),  # frameInd
                matlab.double([0.0]),            # plt=0（不画图）
                matlab.double([float(prev_v)]),
                matlab.double([float(prev_gz)]),
                nargout=8,
            )
            prev_v  = float(v)
            prev_gz = float(gz)
            ego_motion_list.append([prev_v, float(vx_r), float(vy_r), prev_gz])
        except matlab.engine.MatlabExecutionError as exc:
            print(f"  [警告] 第 {k} 帧 estimEgoMotion MATLAB 执行错误: {exc}")
            ego_motion_list.append([prev_v, 0.0, prev_v, prev_gz])

        if (k + 1) % 50 == 0:
            print(f"  进度: {k + 1}/{N} 帧")

    ego_motion = np.array(ego_motion_list, dtype=np.float64)  # (N, 4)

    # 相邻帧时间差（秒），用于 EKF
    dt = float(np.median(np.diff(timestamps)) * 1e-6) if N > 1 else 0.1

    # EKF 需要至少 2 帧才有意义
    if N < 2:
        print("[警告] 帧数不足（N<2），跳过 EKF，直接使用 GPS 轨迹。")
        x_est = np.column_stack([
            ego_poses[:N],
            yaw_all[:N],
            ego_motion[:, 3],
        ])
        eng.quit()
        print("[MATLAB] 引擎已关闭。")
        return ego_motion, x_est

    print(f"[EKF] 运行 run_ekf_odometry，dt={dt:.4f}s ...")

    em_ml  = matlab.double(ego_motion.tolist())
    gps_ml = matlab.double(ego_poses[:N].tolist())
    yaw_ml = matlab.double(np.degrees(yaw_all[:N]).reshape(-1, 1).tolist())
    gz_ml  = matlab.double(ego_motion[:, 3].reshape(-1, 1).tolist())

    try:
        x_est_ml = eng.run_ekf_odometry(
            em_ml, gps_ml, yaw_ml, gz_ml,
            matlab.double([dt]),
            matlab.double([]),   # Q（使用默认值）
            matlab.double([]),   # R（使用默认值）
            nargout=1,
        )
        x_est = np.array(x_est_ml, dtype=np.float64)  # (N, 4)
    except matlab.engine.MatlabExecutionError as exc:
        print(f"  [警告] run_ekf_odometry MATLAB 执行错误: {exc}，改用 GPS 轨迹。")
        x_est = np.column_stack([
            ego_poses[:N],
            yaw_all[:N],
            ego_motion[:, 3],
        ])

    eng.quit()
    print("[MATLAB] 引擎已关闭。")
    return ego_motion, x_est


# ---------------------------------------------------------------------------
# 结果保存
# ---------------------------------------------------------------------------

def save_results(result_dir, ego_motion, x_est, ego_poses, yaw_all, timestamps):
    """将估计结果保存为 ``.mat`` 和 ``.csv`` 文件。

    Parameters
    ----------
    result_dir : str
    ego_motion : np.ndarray, shape (N, 4)
    x_est : np.ndarray, shape (N, 4)
    ego_poses : np.ndarray, shape (N, 2)
    yaw_all : np.ndarray, shape (N,)
    timestamps : np.ndarray, shape (N,)
    """
    os.makedirs(result_dir, exist_ok=True)
    N = x_est.shape[0]

    mat_path = os.path.join(result_dir, "slam_result.mat")
    savemat(mat_path, {
        "x_est":      x_est,           # (N,4): x, y, theta, gz
        "ego_motion": ego_motion,       # (N,4): v, vx_r, vy_r, gz
        "gps_poses":  ego_poses[:N],    # (N,2): GPS x, y
        "gps_yaw":    yaw_all[:N],      # (N,): rad
        "timestamps": timestamps[:N],   # (N,): us
    })
    print(f"[保存] MATLAB 结果: {mat_path}")

    csv_path = os.path.join(result_dir, "trajectory.csv")
    header = "timestamp_us,x_est,y_est,theta_est,gps_x,gps_y"
    rows = np.column_stack([
        timestamps[:N],
        x_est[:, 0], x_est[:, 1], x_est[:, 2],
        ego_poses[:N, 0], ego_poses[:N, 1],
    ])
    np.savetxt(csv_path, rows, delimiter=",", header=header, comments="")
    print(f"[保存] 轨迹 CSV:   {csv_path}")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("=" * 60)
    print("nuScenes SLAM 主流程")
    print(f"  scene_dir       : {args.scene_dir}")
    print(f"  matlab_code_dir : {args.matlab_code_dir}")
    print(f"  result_dir      : {args.result_dir}")
    print("=" * 60)

    # 1. 加载场景数据
    ego_poses, yaw_all, timestamps, radar_frames = load_scene_data(args.scene_dir)

    # 2. 运行 MATLAB 管道（estimEgoMotion + EKF）
    ego_motion, x_est = run_matlab_pipeline(
        radar_frames, ego_poses, yaw_all, timestamps, args.matlab_code_dir
    )

    # 3. 保存结果
    save_results(args.result_dir, ego_motion, x_est, ego_poses, yaw_all, timestamps)

    print("\n✅ 完成！结果已保存到:", args.result_dir)


if __name__ == "__main__":
    main()
