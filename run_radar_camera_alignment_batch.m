%% ========== 批量：雷达-相机时空对齐（供 RANSAC 语义加权使用） ==========
% 用途：对 img_output 里全部图像与雷达帧做时间对齐，输出 .mat 供 RANSAC_2DOF3_XJR 读取。
% 依赖：先运行 yolov10.py 得到 img_output 与 semantic_results.mat；本脚本只做对齐并写 mat。
% 与 try0228.m 关系：try0228 是单图交互+可视化；本脚本不画图、不交互，仅批量输出对齐结果。
clear; clc;

% ========== 配置（与 RANSAC 使用同一 datapath） ==========
datapath = 'E:/RAL_MultiSensor/2022-09-21-17-20-42/data';  % 与 RANSAC 一致，可用 / 或 \
radar_sync_dir = fullfile(datapath, 'Radar_Sync');
img_output_dir = fullfile(datapath, 'img_output');
output_mat_path = fullfile(datapath, 'radar_camera_alignment.mat');

% ========== 加载雷达时间戳 ==========
timestamp_radar_f = importdata(fullfile(radar_sync_dir, 'timestamp_radar_f.mat'));
radar_timestamps = reshape(timestamp_radar_f, [], 1);
num_radar_frames = length(radar_timestamps);

% ========== 加载 img_output 图像列表并按时间戳排序 ==========
img_files = dir(fullfile(img_output_dir, '*.jpg'));
if isempty(img_files)
    error('未找到图像: %s', img_output_dir);
end
image_times = zeros(length(img_files), 1);
for i = 1:length(img_files)
    base = erase(img_files(i).name, '_detected.jpg');
    image_times(i) = str2double(base);
end
[image_times, sort_idx] = sort(image_times);
img_files = img_files(sort_idx);

% ========== 标定参数（与 try0228.m 一致） ==========
K_cam = [921.376281738281, 0, 624.489196777344;
         0, 921.494750976562, 368.375915527344;
         0, 0, 1];
R_radar_to_cam = [1.003389457384155, 0.018606122623860, -0.003116251098663;
                  0.003670257205003, 0.009244979098594, -0.991628647673876;
                  -0.022996566525891, 1.004633280408180, 0.016948508611267];
t_radar_to_cam = [-0.027990630551015; -0.249545008991387; -0.174005935288756];

% ========== 为每一帧雷达找最近的一幅图像（相机帧少时，多帧雷达会共用同一张图，正常） ==========
max_time_diff_ms = inf;  % 可选：若只信任时间差 < 某值，设为如 50；超过的雷达帧 cam_id 置 0，RANSAC 该帧不做语义加权

cam_id_all = zeros(num_radar_frames, 1);
time_diff_ms = zeros(num_radar_frames, 1);
for i = 1:num_radar_frames
    [td, cam_id_all(i)] = min(abs(image_times - radar_timestamps(i)));
    time_diff_ms(i) = td * 1000;
    if time_diff_ms(i) > max_time_diff_ms
        cam_id_all(i) = 0;  % 时间差过大，该帧不用语义
    end
end

% ========== 保存供 RANSAC 使用 ==========
save(output_mat_path, ...
    'cam_id_all', ...           % [num_radar_frames x 1]，每帧雷达对应的相机帧号（索引 semantic）
    'K_cam', ...
    'R_radar_to_cam', ...
    't_radar_to_cam', ...
    'radar_timestamps', ...     % 可选，便于核对
    'image_times');             % 可选，与 img_files 顺序一致

fprintf('\n========== 批量时空对齐完成 ==========\n');
fprintf('  雷达帧数: %d  |  图像数: %d（相机少时多帧雷达共用一张图，正常）\n', num_radar_frames, length(img_files));
fprintf('  输出:     %s\n', output_mat_path);
fprintf('  时间差(ms): 均值 %.2f, 最大 %.2f\n', mean(time_diff_ms), max(time_diff_ms));
if isfinite(max_time_diff_ms)
    fprintf('  有效语义帧数（时间差<=%.0fms）: %d\n', max_time_diff_ms, sum(cam_id_all > 0));
end
fprintf('\n');
