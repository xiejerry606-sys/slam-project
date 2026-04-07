function run_ablation_suite()
clc; close all;

datapath = 'E:\RAL_MultiSensor\2022-09-21-17-20-421\data'; % 你改成你要跑的
out_root = fullfile(datapath, 'result', 'ablation');
if ~exist(out_root,'dir'), mkdir(out_root); end

% 6组：00000，10000，11000，11100，11110，11111
cfg_list = {
    struct('huber',0,'hard',0,'soft',0,'hampel',0,'ema',0), '00000';
    struct('huber',1,'hard',0,'soft',0,'hampel',0,'ema',0), '10000';
    struct('huber',1,'hard',1,'soft',0,'hampel',0,'ema',0), '11000';
    struct('huber',1,'hard',1,'soft',1,'hampel',0,'ema',0), '11100';
    struct('huber',1,'hard',1,'soft',1,'hampel',1,'ema',0), '11110';
    struct('huber',1,'hard',1,'soft',1,'hampel',1,'ema',1), '11111';
};

% ========== 载入数据（复用你原来逻辑，尽量少改） ==========
load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

image_times = timestamp_rgb;
radar_timestamps = timestamp_radar_f;

overlap_start    = max(image_times(1),    radar_timestamps(1));
overlap_end      = min(image_times(end),  radar_timestamps(end));
radar_valid_idx  = find(radar_timestamps >= overlap_start & radar_timestamps <= overlap_end);

if isempty(radar_valid_idx)
    begin_index = 1;
    end_index   = length(radar_timestamps);
else
    begin_index = radar_valid_idx(1);
    end_index   = radar_valid_idx(end);
end

data      = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
radarData = data.radarData_front;
gpsData   = data.gpsData;
gpsSpeed  = gpsData(:,3);
yawData   = data.yawData;
imuGz     = data.gz;

utils        = Utils;
sensorParams = utils.sensorParams(1);
dt           = sensorParams.dt;
referPtSpeed = utils.referPtSpeed(gpsSpeed, imuGz, sensorParams);

numFrames  = length(radarData);

% ========== 逐配置跑 ==========
for i = 1:size(cfg_list,1)
    cfg = cfg_list{i,1};
    tag = cfg_list{i,2};

    out_dir = fullfile(out_root, tag);
    if ~exist(out_dir,'dir'), mkdir(out_dir); end
    fprintf("\n=== Ablation %s ===\n", tag);

    clear estimEgoMotion_ablation; %#ok<CLSCR>

    ego_motion = zeros(numFrames, 5);
    prev_v  = 0;
    prev_gz = 0;

    for ind = 1:numFrames
        points = radarData{ind};
        if isempty(points) || size(points,2) < 4
            ego_motion(ind,:) = [prev_v,0,0,prev_gz,0];
            continue;
        end

        w = ones(size(points,1),1);

        [v, gz, flg, ~, ~, model, vx_r, vy_r] = ...
            estimEgoMotion_ablation(points, w, sensorParams, ind+begin_index-1, 0, prev_v, prev_gz, cfg);

        if flg == 1
            prev_v  = v;
            prev_gz = gz;
        end
        ego_motion(ind,:) = [v, vx_r, vy_r, gz, flg];
    end

    % 轨迹（用你原来的 evaluation_adv）
    [rmse, ate_mean, ate_std, ate_max, ate_ratio, pos_est] = ...
        evaluation_adv(numFrames, imuGz, ego_motion, gpsData, yawData, dt);

    % 保存
    save(fullfile(out_dir,'ego_motion.mat'), 'ego_motion','pos_est','rmse','ate_mean','ate_std','ate_max','ate_ratio','cfg');

    f = figure('Visible','off');
    plot(gpsData(1:numFrames,1), gpsData(1:numFrames,2), 'b-', 'LineWidth', 2); hold on;
    plot(pos_est(:,1), pos_est(:,2), 'r--', 'LineWidth', 1.5);
    axis equal; grid on;
    title(sprintf('Ablation %s | RMSE=%.3f', tag, rmse));
    legend('GPS','Estimate');
    saveas(f, fullfile(out_dir, sprintf('traj_%s_rmse_%.3f.png', tag, rmse)));
    close(f);

    % 速度对比
    f = figure('Visible','off');
    subplot(1,2,1);
    plot(ego_motion(:,1)); hold on; plot(referPtSpeed(1:numFrames));
    legend('Pred','Ref'); ylim([-1,3]); xlabel('frames'); ylabel('v(m/s)');
    subplot(1,2,2);
    plot(rad2deg(ego_motion(:,4))); hold on; plot(imuGz(1:numFrames));
    legend('Pred','IMU'); ylim([-80,80]); xlabel('frames'); ylabel('gz(deg/s)');
    saveas(f, fullfile(out_dir, sprintf('signals_%s.png', tag)));
    close(f);

    % 打印汇总
    fprintf("RMSE=%.3f | ATE_mean=%.3f | ATE_max=%.3f | bad=%d/%d\n", ...
        rmse, ate_mean, ate_max, sum(ego_motion(:,5)==0), numFrames);

end

fprintf("\nAll ablations saved to: %s\n", out_root);
end

% ===== 从你 new0327_main.m 复制来的 evaluation_adv（不依赖外部）=====
function [ate_rmse, ate_mean, ate_std, ate_max, ratio, pos_est] = ...
        evaluation_adv(num_frames, imuGz, ego_motion, gpsData, yawData, dt)

    v_est  = ego_motion(1:num_frames, 1);
    w_est  = deg2rad(imuGz(1:num_frames));   % IMU gz

    pos_gt  = gpsData(1:num_frames, 1:2);
    pos_est = zeros(num_frames, 2);
    yaw_est = zeros(num_frames, 1);

    pos_est(1,:) = pos_gt(1,:);
    yaw_est(1)   = deg2rad(yawData(1));

    for i = 2:num_frames
        yaw_est(i) = yaw_est(i-1) + w_est(i-1) * dt;
        th = yaw_est(i-1);
        pos_est(i,:) = pos_est(i-1,:) + v_est(i-1) * dt * [cos(th), sin(th)];
    end

    pos_error = sqrt(sum((pos_est-pos_gt).^2,2));
    ate_rmse=sqrt(mean(pos_error.^2)); ate_mean=mean(pos_error);
    ate_std=std(pos_error); ate_max=max(pos_error);
    traj_length=sum(vecnorm(diff(pos_gt),2,2));
    ratio=pos_error(end)/traj_length;
end