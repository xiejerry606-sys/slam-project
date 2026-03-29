%% run_scene_matlab.m — nuScenes 场景端到端 SLAM 流程（纯 MATLAB）
%
% 使用方式（在 MATLAB 命令行中运行）：
%   scene_dir       = 'E:\path\to\converted_scene';
%   matlab_code_dir = 'E:\nuscenes';
%   result_dir      = 'E:\path\to\results';
%   run_scene_matlab(scene_dir, matlab_code_dir, result_dir)
%
% 参数
%   scene_dir       : extract_nuscenes.py 生成的目录，含 scene0_ego.mat
%                     和 radar_frame_XXXX.mat
%   matlab_code_dir : MATLAB 代码目录（本文件所在目录，加入 path）
%   result_dir      : 结果输出目录（slam_result.mat）
%
% 输出文件（保存到 result_dir）
%   slam_result.mat : x_est (N×4) ego_motion (N×4) gps_poses (N×2)

function run_scene_matlab(scene_dir, matlab_code_dir, result_dir)

if nargin < 1, scene_dir       = pwd; end
if nargin < 2, matlab_code_dir = pwd; end
if nargin < 3, result_dir      = fullfile(scene_dir, 'results'); end

addpath(matlab_code_dir);

fprintf('============================================================\n');
fprintf('nuScenes SLAM 主流程（纯 MATLAB）\n');
fprintf('  scene_dir       : %s\n', scene_dir);
fprintf('  matlab_code_dir : %s\n', matlab_code_dir);
fprintf('  result_dir      : %s\n', result_dir);
fprintf('============================================================\n');

%% -------- 1. 加载场景数据 --------
ego_path = fullfile(scene_dir, 'scene0_ego.mat');
if ~isfile(ego_path)
    error('未找到 ego 位姿文件: %s\n请先运行 extract_nuscenes.py。', ego_path);
end
ego_data   = load(ego_path);           % ego_poses (N×2), yaw_all (N×1), timestamps (N×1)
ego_poses  = ego_data.ego_poses;       % [x_east, y_north] (m)
yaw_all    = ego_data.yaw_all(:);      % rad
timestamps = ego_data.timestamps(:);   % us

frame_files = dir(fullfile(scene_dir, 'radar_frame_*.mat'));
if isempty(frame_files)
    error('未在 %s 中找到 radar_frame_XXXX.mat 文件。', scene_dir);
end
% 按序号排序
[~, sort_idx] = sort({frame_files.name});
frame_files   = frame_files(sort_idx);

N = min(numel(frame_files), numel(yaw_all));
fprintf('[加载] ego 帧数=%d, 雷达帧数=%d, 时长=%.1fs\n', ...
    numel(yaw_all), numel(frame_files), ...
    double(timestamps(end) - timestamps(1)) * 1e-6);

%% -------- 2. 传感器参数 --------
sensorParams.radar_f = [0.0066, -0.4350, 0.8820, 0.70]; % [x, y, h, alpha_deg]
sensorParams.dt      = 0.1;

%% -------- 3. 逐帧估计自车运动 --------
ego_motion = zeros(N, 4);   % [v, vx_r, vy_r, gz]
prev_v  = 0;
prev_gz = 0;

fprintf('[估计] 共 %d 帧，逐帧调用 estimEgoMotion ...\n', N);
for k = 1:N
    mat_k = load(fullfile(scene_dir, frame_files(k).name));
    pts_raw = mat_k.points;  % (M, 4): x, y, vx_comp, vy_comp

    % 转换为 estimEgoMotion 所需格式：[x, y, z, doppler_v]
    pts = nuscenes_pts_to_radar_format(pts_raw);

    % 语义权重全为 1（无语义信息）
    w = ones(size(pts, 1), 1);

    try
        [v, gz, ~, ~, ~, ~, vx_r, vy_r] = estimEgoMotion( ...
            pts, w, sensorParams, k, 0, prev_v, prev_gz);
        prev_v  = v;
        prev_gz = gz;
    catch ME
        warning('第 %d 帧 estimEgoMotion 出错: %s', k, ME.message);
        v = prev_v; gz = prev_gz; vx_r = 0; vy_r = prev_v;
    end

    ego_motion(k, :) = [v, vx_r, vy_r, gz];

    if mod(k, 50) == 0
        fprintf('  进度: %d/%d 帧\n', k, N);
    end
end

%% -------- 4. EKF 里程计 --------
if N < 2
    dt = 0.1;
    warning('帧数不足（N<2），使用默认 dt=0.1s。');
else
    dt = median(diff(double(timestamps(1:N)))) * 1e-6;   % 秒
    if ~isfinite(dt) || dt <= 0, dt = 0.1; end
end

% EKF 需要至少 2 帧才有意义
if N < 2
    warning('帧数不足（N<2），跳过 EKF，直接使用 GPS 轨迹。');
    x_est = [ego_poses(1:N,:), yaw_all(1:N), ego_motion(:,4)];
    gps_poses = ego_poses(1:N,:);
    gps_yaw   = yaw_all(1:N);
    if ~isfolder(result_dir), mkdir(result_dir); end
    save_path = fullfile(result_dir, 'slam_result.mat');
    save(save_path, 'x_est', 'ego_motion', 'gps_poses', 'gps_yaw', 'timestamps');
    fprintf('[保存] MATLAB 结果: %s\n', save_path);
    fprintf('\n✅ 完成（帧数不足，跳过 EKF）！结果已保存到: %s\n', result_dir);
    return;
end

fprintf('[EKF] 运行 run_ekf_odometry，dt=%.4fs ...\n', dt);

gps_sub = ego_poses(1:N, :);
yaw_deg = rad2deg(yaw_all(1:N));
gz_imu  = ego_motion(:, 4);

try
    x_est = run_ekf_odometry(ego_motion, gps_sub, yaw_deg, gz_imu, dt, [], []);
catch ME
    warning('run_ekf_odometry 出错: %s，改用 GPS 轨迹。', ME.message);
    x_est = [gps_sub, yaw_all(1:N), ego_motion(:,4)];
end

%% -------- 5. 保存结果 --------
if ~isfolder(result_dir), mkdir(result_dir); end

save_path = fullfile(result_dir, 'slam_result.mat');
gps_poses = gps_sub;
gps_yaw   = yaw_all(1:N);
save(save_path, 'x_est', 'ego_motion', 'gps_poses', 'gps_yaw', 'timestamps');
fprintf('[保存] MATLAB 结果: %s\n', save_path);

fprintf('\n✅ 完成！结果已保存到: %s\n', result_dir);

end  % function run_scene_matlab


%% -------- 辅助函数 --------

function pts_radar = nuscenes_pts_to_radar_format(pts_nuscenes)
% 将 nuScenes 雷达点 [x, y, vx_comp, vy_comp] 转换为
% estimEgoMotion 期望的 [x, y, z, doppler_v] 格式。

M = size(pts_nuscenes, 1);
pts_radar = zeros(M, 4);
pts_radar(:, 1) = pts_nuscenes(:, 1);   % x
pts_radar(:, 2) = pts_nuscenes(:, 2);   % y
pts_radar(:, 3) = 0;                     % z（近似为 0）

x  = pts_nuscenes(:, 1);
y  = pts_nuscenes(:, 2);
vx = pts_nuscenes(:, 3);
vy = pts_nuscenes(:, 4);
r_xy = sqrt(x.^2 + y.^2) + 1e-9;
% 径向速度：速度向量在径向方向的投影（朝传感器为负）
pts_radar(:, 4) = -(vx .* x + vy .* y) ./ r_xy;

end
