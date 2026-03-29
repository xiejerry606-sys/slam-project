%% test_one_frame.m — 单帧自车运动估计测试脚本
%
% 用途：从转换好的场景数据中取一帧雷达点云，调用 estimEgoMotion，
%       打印结果并可视化，方便快速验证算法和数据格式是否正常。
%
% 使用方式（在 MATLAB 命令行中运行）：
%   scene_dir       = 'E:\path\to\converted_scene';
%   matlab_code_dir = 'E:\nuscenes';
%   frame_index     = 1;   % 测试第几帧（从 1 开始）
%   test_one_frame(scene_dir, matlab_code_dir, frame_index)

function test_one_frame(scene_dir, matlab_code_dir, frame_index)

if nargin < 1, scene_dir       = pwd; end
if nargin < 2, matlab_code_dir = pwd; end
if nargin < 3, frame_index     = 1;   end

addpath(matlab_code_dir);

fprintf('==============================\n');
fprintf('单帧测试  frame_index = %d\n', frame_index);
fprintf('scene_dir = %s\n', scene_dir);
fprintf('==============================\n');

%% 1. 加载 ego 位姿
ego_path = fullfile(scene_dir, 'scene0_ego.mat');
if ~isfile(ego_path)
    error('未找到 ego 位姿文件: %s', ego_path);
end
ego_data = load(ego_path);

%% 2. 加载指定帧的雷达点云
frame_name = sprintf('radar_frame_%04d.mat', frame_index - 1);
frame_path = fullfile(scene_dir, frame_name);
if ~isfile(frame_path)
    error('未找到雷达帧文件: %s', frame_path);
end
mat_k   = load(frame_path);
pts_raw = mat_k.points;   % (M, 4): x, y, vx_comp, vy_comp

fprintf('[数据] 第 %d 帧雷达点数: %d\n', frame_index, size(pts_raw, 1));

%% 3. 格式转换：nuScenes → estimEgoMotion
pts = nuscenes_pts_to_radar_format(pts_raw);

%% 4. 传感器参数
% radar_f = [x(m), y(m), h(m), alpha(deg)]
%   x, y: 前视雷达相对参考点（前轮中心）的横向/纵向偏移
%   h   : 雷达高度（m）
%   alpha: 雷达朝向偏角（0° 指向 y+，逆时针增大）
sensorParams.radar_f = [0.0066, -0.4350, 0.8820, 0.70];
sensorParams.dt      = 0.1;  % 雷达帧率对应时间步长（秒）

%% 5. 调用 estimEgoMotion（显示图形）
w = ones(size(pts, 1), 1);

[v, gz, flg, pts_in, data_in, model, vx_r, vy_r] = estimEgoMotion( ...
    pts, w, sensorParams, frame_index, 1, 0, 0);

%% 6. 打印结果
fprintf('\n[结果]\n');
fprintf('  v     = %.4f m/s\n', v);
fprintf('  gz    = %.4f rad/s\n', gz);
fprintf('  flg   = %d\n', flg);
fprintf('  model = [%.4f, %.4f]\n', model(1), model(2));
fprintf('  vx_r  = %.4f m/s,  vy_r = %.4f m/s\n', vx_r, vy_r);
fprintf('  内点数 = %d / %d\n', size(pts_in, 1), size(pts, 1));

%% 7. GPS 参考
ego_poses  = ego_data.ego_poses;
yaw_all    = ego_data.yaw_all(:);
if frame_index <= numel(yaw_all)
    fprintf('\n[GPS 参考]\n');
    fprintf('  ego pos  = (%.2f, %.2f) m\n', ...
        ego_poses(frame_index, 1), ego_poses(frame_index, 2));
    fprintf('  ego yaw  = %.4f rad\n', yaw_all(frame_index));
end

end  % function test_one_frame


%% -------- 辅助函数 --------

function pts_radar = nuscenes_pts_to_radar_format(pts_nuscenes)
M = size(pts_nuscenes, 1);
pts_radar = zeros(M, 4);
pts_radar(:, 1) = pts_nuscenes(:, 1);
pts_radar(:, 2) = pts_nuscenes(:, 2);
pts_radar(:, 3) = 0;

x  = pts_nuscenes(:, 1);
y  = pts_nuscenes(:, 2);
vx = pts_nuscenes(:, 3);
vy = pts_nuscenes(:, 4);
r_xy = sqrt(x.^2 + y.^2) + 1e-9;
pts_radar(:, 4) = -(vx .* x + vy .* y) ./ r_xy;
end
