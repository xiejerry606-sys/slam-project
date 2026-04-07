clear; clc; close all;
%     'E:\RAL_MultiSensor\2022-09-21-17-20-42\data';
%     'E:\RAL_MultiSensor\2022-09-21-17-35-50\data';
%     'E:\RAL_MultiSensor\2022-11-30-17-07-38\data';
%     'E:\RAL_MultiSensor\2022-11-30-17-19-45\data';
 %    'E:\RAL_MultiSensor\2022-12-09-16-39-59\data';
 %    'E:\RAL_MultiSensor\2022-12-09-16-53-43\data';
 %    'E:\RAL_MultiSensor\2023-01-07-16-35-22\data';
 %    'E:\RAL_MultiSensor\2023-01-16-15-17-32\data';
 %    'E:\RAL_MultiSensor\2023-01-17-17-03-29\data';
 %    'E:\RAL_MultiSensor\2023-01-17-17-18-40\data';
% 定义所有datapath时间目录
datapaths = {
    'E:\RAL_MultiSensor\2023-01-17-17-32-02\data';
    'E:\RAL_MultiSensor\2023-04-10-20-49-45\data'
};

% 遍历所有datapath
for pathIdx = 1:length(datapaths)
    datapath = datapaths{pathIdx}; % 当前数据路径
    fprintf('Processing datapath: %s\n', datapath);%命令行

    % 检查路径是否存在
    if ~isfolder(datapath)
        warning('Datapath does not exist: %s', datapath);
        continue;
    end

    % 确保 `result` 目录存在
    result_dir = fullfile(datapath, 'result');
    if ~exist(result_dir, 'dir')
        mkdir(result_dir);
    end

    % 对ekf=true和ekf=false分别运算
    for ekf = [true, false]
        fprintf('\nRunning with ekf = %s\n', string(ekf));%命令行

        % 设置日志文件路径
        log_filename = sprintf('ekf_%s.txt', lower(string(ekf)));
        log_path = fullfile(result_dir, log_filename);

        % 打开日志文件，写入日志
        log_file = fopen(log_path, 'w');

        %% 载入数据
        load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
        load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
        load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

        image_times = timestamp_rgb;
        img_folder  = fullfile(datapath, 'img_output');
        img_files   = dir(fullfile(img_folder, '*.jpg'));
        if length(img_files) ~= length(image_times)
            warning('图像数量(%d)和时间戳数量(%d)不匹配', length(img_files), length(image_times));
        end

        radar_timestamps = timestamp_radar_f;
        overlap_start    = max(image_times(1),    radar_timestamps(1));
        overlap_end      = min(image_times(end),  radar_timestamps(end));
        radar_valid_idx  = find(radar_timestamps >= overlap_start & radar_timestamps <= overlap_end);
        
        % 2. 安全边界检查（关键！）
        if isempty(radar_valid_idx)
            warning('无雷达-相机重合数据，使用全部雷达数据');
            begin_index = 1;
            end_index   = length(radar_timestamps);
        else
            begin_index = radar_valid_idx(1);
            end_index   = radar_valid_idx(end);
            
            % 3. 确保索引不超出所有数据的安全范围（最关键的一步！）
            load(fullfile(datapath, 'gpsData_Sync.mat')); % 预加载GPS数据获取长度
            gps_length = size(gpsData, 1);
            imu_length = length(importdata(fullfile(datapath, 'imuData.mat')));
            max_val_ind = min(gps_length,imu_length);
            
            % 强制索引在安全范围内
            begin_index = max(1, min(begin_index, max_val_ind));
            end_index   = max(begin_index, min(end_index, max_val_ind));
            
            fprintf('安全索引范围: %d ~ %d (GPS长度:%d | IMU长度:%d)\n', ...
                    begin_index, end_index, gps_length, imu_length);
        end

        pltflg = 0;
        data      = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
        radarData = data.radarData_front;
        gpsData   = data.gpsData;
        gpsSpeed  = gpsData(:,3);
        yawData   = data.yawData;
        imuGz     = data.gz;

        %% 初始化变量
        utils        = Utils;
        sensorParams = utils.sensorParams(1);
        dt           = sensorParams.dt;
        referPtSpeed = utils.referPtSpeed(gpsSpeed, imuGz, sensorParams);

        numFrames  = length(radarData);
        ego_motion = zeros(numFrames, 5);
        points_fit = cell(numFrames,1);
        data_fit   = cell(numFrames,1);
        models_raw = zeros(numFrames,2);
        run_time   = zeros(numFrames,1);

        prev_v  = 0;
        prev_gz = 0;
        lastlen = 0;

        %% 主循环
        for ind = 1:numFrames
            points = radarData{ind};
            if isempty(points) || size(points,2) < 3, continue; end

            w = ones(size(points,1), 1); % 默认权重为1
            t_start = convertTo(datetime('now','TimeZone','Asia/Shanghai'), 'posixtime');

            [v, gz, flg, pts_inliers, data_inliers, model, vx_r, vy_r] = ...
                estimEgoMotion(points, w, sensorParams, ind+begin_index-1, pltflg, prev_v, prev_gz);

            % 只有估计成功才更新 prev
            if flg == 1
                prev_v  = v;
                prev_gz = gz;
            end

            ego_motion(ind,:) = [v, vx_r, vy_r, gz, flg];
            points_fit{ind}   = pts_inliers;
            data_fit{ind}     = data_inliers;
            models_raw(ind,:) = model;

            t_end = convertTo(datetime('now','TimeZone','Asia/Shanghai'), 'posixtime');
            run_time(ind) = t_end - t_start;
            lastlen = simpleProgressBar2(ind, numFrames, lastlen);
        end

        bias = mean(ego_motion(:,1)) - mean(referPtSpeed); % 计算系统偏置,某个场景的所有帧循环完之后计算

        % 轨迹估计
        if ekf
            pos_est = run_ekf_odometry(ego_motion, gpsData, yawData, imuGz, dt, [], []);
            [rmse, ate_mean, ate_std, ate_max, ate_ratio] = evaluation_adv_track(pos_est, gpsData);
        else
            [rmse, ate_mean, ate_std, ate_max, ate_ratio, pos_est] = ...
                evaluation_adv(numFrames, imuGz, ego_motion, gpsData, yawData, dt);
        end

        % 对比，找到底是速度的问题还是偏航角的问题
        % 假设 referPtSpeed(gps出来的真实速度）和 yawData 与 gpsData 已经按同样索引对齐（长度相同）
        N = min(numel(referPtSpeed), size(gpsData,1));
        v_true = referPtSpeed(1:N);           % m/s
        yaw_true = deg2rad(yawData(1:N));     % rad

        %1.pos_sim:真值速度+真值航向角
        pos_sim = zeros(N,2); pos_sim(1,:) = gpsData(1,1:2);        % 以 GPS 首帧为起点
        for i = 2:N
            th = yaw_true(i-1);
            pos_sim(i,1) = pos_sim(i-1,1) + v_true(i-1)*cos(th)*dt; 
            pos_sim(i,2) = pos_sim(i-1,2) + v_true(i-1)*sin(th)*dt;
        end
        
        pos_err_sim = sqrt(sum((pos_sim - gpsData(1:N,1:2)).^2,2));
        fprintf('真值速度+真值航向角 vs GPS: ATE RMSE=%.3f m, end_err=%.3f m\n', sqrt(mean(pos_err_sim.^2)), pos_err_sim(end));
        
        %2.pos_sim_pred:雷达速度+真值航向角
        v_pred = ego_motion(1:N,1);%雷达预测的速度
        pos_sim_pred = zeros(N,2); pos_sim_pred(1,:) = gpsData(1,1:2);
        for i=2:N
            th = yaw_true(i-1); %真实角度
            pos_sim_pred(i,:) = pos_sim_pred(i-1,:) + v_pred(i-1)* dt * [cos(th), sin(th)]; %预测速度
        end
        pos_err_sim = sqrt(sum((pos_sim_pred - gpsData(1:N,1:2)).^2,2));
        fprintf('雷达速度+真值航向角 vs GPS: ATE RMSE=%.3f m, end_err=%.3f m\n', sqrt(mean(pos_err_sim.^2)), pos_err_sim(end));
        
        %3.pos_sim_true:真实的速度+自己的航向角
        pos_sim_true= zeros(N,2); pos_sim_true(1,:) = gpsData(1,1:2);
        w_est  = deg2rad(imuGz(1:numFrames));   % IMU gz（不用yawData）
        yaw_est = zeros(numFrames,1);yaw_est(1)= deg2rad(yawData(1)); %初始航向角对齐      
        for i = 2:N
            yaw_est(i) = yaw_est(i-1) + w_est(i-1) * dt;
            th = yaw_est(i-1);
            pos_sim_true(i,:) = pos_sim_true(i-1,:) + v_true(i-1) * dt * [cos(th), sin(th)];
        end
        pos_err_sim = sqrt(sum((pos_sim_true - gpsData(1:N,1:2)).^2,2));
        fprintf('真值速度+imu航向角 vs GPS: ATE RMSE=%.3f m, end_err=%.3f m\n', sqrt(mean(pos_err_sim.^2)), pos_err_sim(end));
        
        % 画对比
        f = figure('Visible','off') ;  
        plot(gpsData(1:N,1), gpsData(1:N,2), 'b-', 'LineWidth',2); hold on; %gps
        %plot(pos_sim(:,1), pos_sim(:,2), 'g--'，'LineWidth',1.5); %v_true+yaw，验证积分方法
        plot(pos_sim_pred(:,1), pos_sim_pred(:,2), 'm:', 'LineWidth',1.2); %v_pred+yaw/gps 很好
        plot(pos_sim_true(:,1), pos_sim_true(:,2), 'g', 'LineWidth',1.2); %v_true+imu 也比较好
        plot(pos_est(1:N,1), pos_est(1:N,2), 'r--', 'LineWidth',1.5); %v_pred+imu 差
        legend('GPS','int(v_{pred}+yaw)','int(v_{true}+imu)','Our_method');
        axis equal; grid on;
        saveas(gcf, fullfile(result_dir, sprintf('ekf_%s_all_compare.png', lower(string(ekf)))));
        close(f);

        % 保存结果
        f = figure('Visible','off');   % 不显示窗口
        plot(gpsData(:,1), gpsData(:,2), 'b-', 'LineWidth', 2); hold on;
        plot(pos_est(:,1), pos_est(:,2), 'r--', 'LineWidth', 1.5);
        axis equal; grid on;
        xlabel('东向(m)'); ylabel('北向(m)');
        title(sprintf('轨迹对比  RMSE=%.3f',rmse));
        legend('GPS真实轨迹', '估计轨迹');
        saveas(gcf, fullfile(result_dir, sprintf('ekf_%s_1.png', lower(string(ekf)))));
        close(f);

        f = figure('Visible','off') ;  % 不显示窗口
        subplot(1,2,1), plot(ego_motion(:,1)); hold on, plot(referPtSpeed);
        legend('Pred','GPS'); ylim([-1,3]); xlabel('frames'); ylabel('vy(m/s)');
        subplot(1,2,2), plot(rad2deg(ego_motion(:,4))); hold on, plot(imuGz);
        legend('Pred','IMU'); ylim([-80,80]); xlabel('frames'); ylabel('gz(deg/s)');
        saveas(gcf, fullfile(result_dir, sprintf('ekf_%s_2.png', lower(string(ekf)))));
        close(f);
        
        %找空的帧/重复利用上一个v_pred的帧
        bad_mask = (ego_motion(:,5) == 0); num_bad = sum(bad_mask);
        d = diff([0; bad_mask; 0]);
        run_starts = find(d == 1);
        run_ends   = find(d == -1) - 1;
        run_len    = run_ends - run_starts + 1;
 
        fprintf(log_file, 'Trajectory Evaluation Results for ekf=%s\n', string(ekf));
        if isempty(run_len)
            fprintf('bad frames: %d, max bad run: 0\n', num_bad);
            fprintf(log_file, 'bad frames: %d, max bad run: 0\n', num_bad); % 仅写关键信息
        else
            fprintf('bad frames: %d, max bad run: %d\n', num_bad, max(run_len));
            fprintf(log_file, 'bad frames: %d, max bad run: %d\n', num_bad, max(run_len)); % 仅写关键信息
        end
        
        vy_rmse = sqrt(mean((referPtSpeed - ego_motion(:,1)).^2));
        gz_rmse = sqrt(mean((imuGz - rad2deg(ego_motion(:,4))).^2));
        fprintf('vy_rmse=%.4f,  gz_rmse=%.4f\n', vy_rmse, gz_rmse);

        % ====================== 日志文件：只写关键结果 ======================
        fprintf(log_file, 'RMSE = %.3f\n', rmse);
        fprintf(log_file, 'ATE Mean = %.3f | ATE Std = %.3f | ATE Max = %.3f\n', ate_mean, ate_std, ate_max);
        fprintf(log_file, 'Drift Ratio = %.3f\n', ate_ratio);
        fprintf(log_file, 'System Bias = %.4f m/s\n', bias);
        fprintf(log_file, 'vy_rmse = %.4f | gz_rmse = %.4f\n', vy_rmse, gz_rmse);
        fprintf(log_file, '=========================================\n\n');

        fclose(log_file);
    end
end

%% 评估函数
function [ate_rmse,ate_mean,ate_std,ate_max,ratio] = evaluation_adv_track(x_est, gpsData)
    N = min(size(x_est,1), size(gpsData,1));
    pos_gt  = gpsData(1:N,1:2);
    pos_est = x_est(1:N,1:2);
    pos_error = sqrt(sum((pos_est-pos_gt).^2, 2));
    ate_rmse = sqrt(mean(pos_error.^2));
    ate_mean = mean(pos_error);
    ate_std  = std(pos_error);
    ate_max  = max(pos_error);
    traj_length = sum(vecnorm(diff(pos_gt),2,2));  %所有相邻点的欧式距离之和（即轨迹总长度）。
    ratio = pos_error(end) / traj_length;
end

function [ate_rmse, ate_mean, ate_std, ate_max, ratio, pos_est] = ...
        evaluation_adv(num_frames, imuGz, ego_motion, gpsData, yawData, dt)
    v_est  = ego_motion(1:num_frames, 1);
    w_est  = deg2rad(imuGz(1:num_frames));   % IMU gz（不用yawData）

    pos_gt  = gpsData(1:num_frames, 1:2);
    pos_est = zeros(num_frames, 2);
    yaw_est = zeros(num_frames, 1);

    pos_est(1,:) = pos_gt(1,:);
    yaw_est(1)   = deg2rad(yawData(1));       % 只用第一帧初始航向（合理）
    % ========== 中点积分（比Euler更准，转弯段误差更小）==========
    for i = 2:num_frames
        % 先用gz预积分下一帧yaw
        yaw_est(i) = yaw_est(i-1) + w_est(i-1) * dt;
        % 
        % % 中点yaw = 前后两帧航向的平均
        % th_mid = 0.5 * (yaw_est(i-1) + yaw_est(i));
        % 
        % % 中点速度 = 前后两帧速度的平均
        % if i < num_frames
        %     v_mid = 0.5 * (v_est(i-1) + v_est(i));
        % else
        %     v_mid = v_est(i-1);
        % end
        th = yaw_est(i-1);
        pos_est(i,:) = pos_est(i-1,:) + v_est(i-1) * dt * [cos(th), sin(th)];
    end
    pos_error = sqrt(sum((pos_est-pos_gt).^2,2));
    ate_rmse=sqrt(mean(pos_error.^2)); ate_mean=mean(pos_error);
    ate_std=std(pos_error); ate_max=max(pos_error);
    traj_length=sum(vecnorm(diff(pos_gt),2,2));
    ratio=pos_error(end)/traj_length;
end

function lastlen = simpleProgressBar2(curr, total, lastlen)
    percent  = floor(100*curr/total);
    num_hash = floor(40*percent/100);
    bar_str  = [repmat('#',1,num_hash), repmat('-',1,40-num_hash)];
    prt = sprintf('进度: [%s] %3d%% (%d/%d)', bar_str, percent, curr, total);
    fprintf(repmat('\b',1,lastlen)); fprintf('%s',prt);lastlen = length(prt);
    if curr==total, fprintf('\n'); lastlen=0; end
end

