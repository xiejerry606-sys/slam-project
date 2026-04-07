%% Load data
clear,clc,close all
datapath = 'E:\RAL_MultiSensor\2022-09-21-17-35-50\data';  % 基础路径

% ========== 加载数据 ==========
load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

image_times = timestamp_rgb;
img_folder = fullfile(datapath,'img_output');
img_files = dir(fullfile(img_folder, '*.jpg'));

num_images = length(img_files);
num_timestamps = length(image_times);
if num_images ~= num_timestamps
    warning('图像数量(%d)和时间戳数量(%d)不匹配', num_images, num_timestamps);
end

radar_timestamps = timestamp_radar_f;

% ========== 找重叠段 ==========
overlap_start = max(image_times(1), radar_timestamps(1));
overlap_end   = min(image_times(end), radar_timestamps(end));

radar_valid_idx = find((radar_timestamps >= overlap_start) & (radar_timestamps <= overlap_end));
begin_index = radar_valid_idx(1);
end_index   = radar_valid_idx(end);

pltflg = 0;
data = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
radarData = data.radarData_front; % [x,y,z,v,rangeInd,dopplerInd,logMag]
gpsData   = data.gpsData;         % [xEast,yNorth,speed,mode]
gpsSpeed  = gpsData(:,3);
yawData   = data.yawData;
imuGz     = data.gz;              % deg/s

%% ===== 选择 =====
use_semantic_weight = true;
tracklet = false;   % 你说先不用
ekf = true;

%% ===== 预处理 =====
alignment_mat_path = fullfile(datapath, 'radar_camera_alignment.mat');
semantic_mat_path  = fullfile(datapath, 'semantic_results.mat');

sem = []; cam_id_all = []; K_cam = []; R_radar_to_cam = []; t_radar_to_cam = [];
if use_semantic_weight
    if exist(alignment_mat_path, 'file') ~= 2
        warning('radar_camera_alignment.mat 未找到，语义加权已关闭。');
        use_semantic_weight = false;
    else
        aln = load(alignment_mat_path);
        cam_id_all      = aln.cam_id_all;
        K_cam           = aln.K_cam;
        R_radar_to_cam  = aln.R_radar_to_cam;
        t_radar_to_cam  = aln.t_radar_to_cam;
    end

    if use_semantic_weight && exist(semantic_mat_path, 'file') == 2
        sem = load(semantic_mat_path);
    else
        if use_semantic_weight
            warning('semantic_results.mat 未找到，语义加权已关闭。');
        end
        use_semantic_weight = false;
    end
end

utils = Utils;
sensorParams = utils.sensorParams(1);
dt = sensorParams.dt;
referPtSpeed = utils.referPtSpeed(gpsSpeed,imuGz,sensorParams);

numFrames = length(radarData);
ego_motion = zeros(numFrames,5);
points_fit = cell(numFrames,1);
data_fit   = cell(numFrames,1);
models_raw = zeros(numFrames,2);
run_time   = zeros(numFrames,1);

prev_v = 0;
prev_gz = 0;
lastlen = 0;

% tracklet相关保留（即便不用）
last_frame_info = struct('bboxes_prev',zeros(0,4),'labels_prev',{{}},'ids_prev',zeros(0,1), ...
                         'bboxes_curr',zeros(0,4),'labels_curr',{{}},'next_track_id',1);
tracklet_map = containers.Map('KeyType','int32','ValueType','any');
tracklet_winsz = 5;

%% 主循环
for ind = 1:numFrames
    points = radarData{ind};
    
    if isempty(points) || size(points, 2) < 3
        warning('Frame %d: points 数据为空或列数不足，跳过处理\n', ind);
        continue;  % 跳过当前帧
    end

    if use_semantic_weight && ~isempty(sem) && isfield(sem, 'semantic') 
        global_radar_idx = begin_index + ind - 1;
        cam_id = cam_id_all(global_radar_idx);
        [w, uv, bboxes_curr, labels_curr] = semantic_weight( ...
            points, use_semantic_weight, sem, cam_id, ...
            K_cam, R_radar_to_cam, t_radar_to_cam);
    else
        w = ones(size(points,1), 1);
        uv = nan(size(points,1), 2);
        bboxes_curr = zeros(0,4);
        labels_curr = {};
    end
    
    if isempty(points) || size(points, 2) < 3   %再次鉴别是否有足够的点
        warning('Frame %d: points 数据为空或列数不足，跳过处理\n', ind);
        continue;  % 跳过当前帧
    end

    last_frame_info.bboxes_curr = bboxes_curr;
    last_frame_info.labels_curr = labels_curr;

    if tracklet
        [w, ~, tracklet_map, last_frame_info] = ...
            tracklet_smooth_weights(w, uv, last_frame_info, tracklet_map, tracklet_winsz, tracklet);
    end

    t_start = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');

    [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = ...
        estimEgoMotion(points, w, sensorParams, ind+begin_index-1, pltflg, prev_v, prev_gz, dt);

    if flg == 1
        prev_v = v;
        prev_gz = gz;
    end

    ego_motion(ind,:) = [v,vx_r,vy_r,gz,flg];
    points_fit{ind} = pts_inliers;
    data_fit{ind} = data_inliers;
    models_raw(ind,:) = model;

    t_end = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');
    run_time(ind) = t_end-t_start;
    lastlen = simpleProgressBar2(ind, numFrames, lastlen);
end

% 主循环结束后加这两行测试一下抖动是否是系统偏置（完全往一个方向偏）
bias = mean(ego_motion(:,1) - referPtSpeed);
fprintf('系统偏置 = %.4f m/s\n', bias);

if ekf
    x_est = run_ekf_odometry(ego_motion, gpsData, yawData, imuGz, dt, [], [], true);
    [rmse, ate_mean, ate_std, ate_max, ate_ratio] = evaluation_adv_track(x_est, gpsData);
else
    scale = 0.9;
    ego_motion(:,1) = ego_motion(:,1) * scale;
    [rmse, ate_mean, ate_std, ate_max, ate_ratio] = evaluation_adv(numFrames, imuGz, ego_motion, gpsData, yawData, dt);
end

fprintf('rmse=%.1f, ate_mean=%.1f ate_std=%.3f, ate_max=%.3f, ate_ratio=%.3f\n',rmse, ate_mean, ate_std, ate_max, ate_ratio);

figure; plot(run_time)
figure();
subplot(1,2,1), plot(ego_motion(:,1)); hold on, plot(referPtSpeed); legend('Pred','GPS'), ylim([-1,3])
subplot(1,2,2), plot(rad2deg(ego_motion(:,4))); hold on, plot(imuGz); legend('Pred','IMU'), ylim([-80,80])

vy_rmse = sqrt(mean((referPtSpeed-ego_motion(:,1)).^2));
gz_rmse = sqrt(mean((imuGz-rad2deg(ego_motion(:,4))).^2));
fprintf('vy_rmse = %4f\n',vy_rmse);
fprintf('gz_rmse = %4f\n',gz_rmse);


%%% Evaluate results
vy_rmse = sqrt(mean((referPtSpeed-ego_motion(:,1)).^2)); 
fprintf('vy_rmse = %4f\n',vy_rmse);
gz_rmse = sqrt(mean((imuGz-rad2deg(ego_motion(:,4))).^2)); 
fprintf('gz_rmse = %4f\n',gz_rmse);
odom_pred = sum(abs(ego_motion(1:end-1,1))*sensorParams.dt);
odom_gpsv = sum(abs(referPtSpeed(1:end-1))*sensorParams.dt);
odom_gps = diff(gpsData(:,1:2));
odom_gps = sum(sqrt(sum(odom_gps.^2,2)));

% record results on figs
subplot(1,2,1), xlabel('frames'), ylabel('vy(m/s)')
subplot(1,2,2), xlabel('frames'), ylabel('gz(deg/s)')

%% RANSAC + Huber + 时序抖动抑制
function [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = ...
    estimEgoMotion(points,w,sensorParams,frameInd,plt,prev_v,prev_gz,dt)

    v = 0; gz = 0; flg = 0;
    pts_inliers = []; data_inliers = []; model = [0,0];
    vx_r = 0; vy_r = 0;

    if size(points,1) < 3, return; end

    points(:,4) = points(:,4)*0.96; % Doppler标定

    coords_r = sensorParams.radar_f(1:2);
    radar_alpha = sensorParams.radar_f(4);

    points = points(points(:,3)>-1.5 & points(:,3)<3,:);
    [clusterind,~] = DBSCAN(points(:,1:2),0.5,5);
    points = points(clusterind~=0,:);
    points = points(points(:,2)>0.3,:);

    if size(points,1) < 3, return; end

    x = points(:,1); y = points(:,2); z = points(:,3);
    cos_phi = sqrt(x.^2+y.^2)./sqrt(x.^2+y.^2+z.^2);
    v_xy = -points(:,4)./cos_phi;
    thet = asin(x./sqrt(x.^2+y.^2));

    validInd = ~isnan(v_xy) & ~isnan(thet) & ~isinf(v_xy) & ~isinf(thet);
    v_xy = v_xy(validInd); thet = thet(validInd);
    points = points(validInd,:); w = w(validInd);
    data = [thet, v_xy, w];

    if size(points,1) < 3
        v = prev_v; gz = prev_gz; flg = 0; return;
    end

    sampleSize = 3; maxDistance = 0.02;
    myfun = @(c,x) c(1)*cos(x-c(2));  % c=[A,phi]

    H0 = [cos(data(:,1)), sin(data(:,1))];
    a0 = (H0'*H0)\(H0'*data(:,2));
    c0 = [norm(a0), atan2(a0(2),a0(1))];

    options = optimoptions('lsqcurvefit','Display','none');
    fitSinFcn  = @(data_) lsqcurvefit(@(c,x_)myfun(c,x_), c0, data_(:,1), data_(:,2), [], [], options);
    evalSinFcn = @(model_,data_) data_(:,3).*sum((data_(:,2)-myfun(model_,data_(:,1))).^2,2);

    [~,inlierIdx] = ransac(data,fitSinFcn,evalSinFcn,sampleSize,maxDistance);
    if numel(inlierIdx) < 3
        v = prev_v; gz = prev_gz; flg = 0; return;
    end

    data_inliers = data(inlierIdx,:);
    pts_inliers = points(inlierIdx,:);

    % -------- Huber-IRLS on inliers (替代普通最小二乘) --------
    th = data_inliers(:,1);
    yv = data_inliers(:,2);
    ws = data_inliers(:,3);

    [a_huber, okHuber] = huber_irls_linear(th, yv, ws); % a=[a1;a2], y≈a1*cos(th)+a2*sin(th)
    if ~okHuber
        v = prev_v; gz = prev_gz; flg = 0; return;
    end

    model = [norm(a_huber), atan2(a_huber(2),a_huber(1))];

    vx_r_tmp = model(1)*sin(model(2));
    vy_r_tmp = model(1)*cos(model(2));

    vx_r = cosd(radar_alpha)*vx_r_tmp - sind(radar_alpha)*vy_r_tmp;
    vy_r = sind(radar_alpha)*vx_r_tmp + cosd(radar_alpha)*vy_r_tmp;

    xr = coords_r(1); yr = coords_r(2);
    gz = -vx_r / yr;
    v_raw = vy_r - gz * xr;

    % -------- 时序抖动抑制：硬跳变 + 动态软阈值 + EMA --------
    persistent v_hist;
    if isempty(v_hist), v_hist = []; end
    v_hist = [v_hist; v_raw];
    if numel(v_hist) > 60, v_hist(1) = []; end

    % 参数（可调）
    dv_hard = 0.9;      % 硬跳变阈值（你说0.9也想抑制）
    M = 20;             % 动态窗口
    k_sigma = 3.0;      % 软阈值倍数
    dv_floor = 0.20;    % 最小软阈值
    dv_ceil  = 0.80;    % 最大软阈值
    alpha_ema = 0.75;   % EMA平滑

    v_tmp = v_raw;

    % 硬跳变先兜底
    if abs(v_tmp - prev_v) > dv_hard
        v_tmp = prev_v;
        gz = prev_gz;
        flg = 0;  %这个不更新？
    else
        % 动态软阈值
        recent = v_hist(max(1,end-M+1):end);
        if isempty(recent), recent = prev_v; end
        dv_soft = k_sigma * std(recent);
        dv_soft = min(max(dv_soft, dv_floor), dv_ceil);

        if abs(v_tmp - prev_v) > dv_soft
            % 超软阈值 -> 限幅而不是硬回退
            v_tmp = prev_v + sign(v_tmp - prev_v) * dv_soft;
            flg = 1;
        else
            flg = 1;
        end
    end

    % === 极短突刺抑制（Hampel风格） ===
    persistent v_med_buf;
    if isempty(v_med_buf), v_med_buf = []; end
    v_med_buf = [v_med_buf; v];
    if numel(v_med_buf) > 7, v_med_buf(1) = []; end  % 7帧窗口

    v_med = median(v_med_buf);
    mad = median(abs(v_med_buf - v_med)) + 1e-6;
    if abs(v - v_med) > 3 * mad
        v_tmp = v_med;   % 把尖峰拉回中值
    end

    % EMA收尾平滑
    v = alpha_ema*prev_v + (1-alpha_ema)*v_tmp;

    if plt == 1
        clf, subplot(1,2,1)
        scatter(data(:,1),data(:,2),4,'r','filled'); hold on
        scatter(data_inliers(:,1),data_inliers(:,2),4,'b','filled')
        thet1 = (-pi/2:0.01:pi/2);
        v_t1 = model(1)*cos(thet1-model(2));
        plot(thet1,v_t1,'g','LineWidth',1.5)
        ylim([-1,3]), view(0,90), grid on, title(num2str(frameInd))
        xlabel('azimuth (rad)'), ylabel('radial velocity (m/s)')

        subplot(1,2,2)
        scatter3(points(:,1),points(:,2),points(:,3),4,'r','filled'); hold on
        scatter3(pts_inliers(:,1),pts_inliers(:,2),pts_inliers(:,3),4,'b','filled')
        xlim([-10,18]), ylim([-1,20]), view(0,90)
        xlabel('x/m'), ylabel('y/m')
        pause(1e-5)
    end
end

function [a, ok] = huber_irls_linear(theta, y, w_sem)
% 拟合: y ≈ a1*cos(theta) + a2*sin(theta)
% 使用 Huber IRLS，融合语义权重 w_sem（w小更可信）
    ok = false;
    n = numel(y);
    if n < 3, a = [0;0]; return; end

    X = [cos(theta), sin(theta)];

    % 将语义权重转成“置信权重”：w_sem越小越可信 -> conf越大
    conf = 1 ./ (w_sem + 1e-3);
    conf = conf / median(conf);

    % 初值：加权最小二乘
    W0 = diag(conf);
    a = (X'*W0*X)\(X'*W0*y);

    delta_base = 0.15;  % 基础动态 Huber 基准（可调）
    alpha_delta = 1.5;  % 适配范围缩放因子（容许参数范围 [1.0, 4.0]）

    % 残差估计动态调整 delta
    if numel(y) > 5  % 至少需要数据点
        mad_residual = 1.4826 * median(abs(y - median(y))) + 1e-6;  % MAD 值计算（比标准差鲁棒）
        delta = alpha_delta * mad_residual;  % 按数据集动态调整阈值
    else
        delta = delta_base;  % 数据不足，使用默认值
    end

    maxIter = 10;
    epsStop = 1e-4;

    for it = 1:maxIter
        r = y - X*a;
        s = 1.4826 * median(abs(r - median(r))) + 1e-6; % MAD尺度
        rn = r / s;

        w_h = ones(size(rn));
        idx = abs(rn) > delta;
        w_h(idx) = delta ./ abs(rn(idx));  % Huber权重

        W = diag(conf .* w_h);
        a_new = (X'*W*X)\(X'*W*y);

        if any(~isfinite(a_new)), return; end
        if norm(a_new - a) < epsStop
            break;
        end
        a = a_new;
    end
    ok = true;
end

%% 评估函数（与你原来保持一致）
function [ate_rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv(num_frames,imuGz,ego_motion,gpsData,yawData,dt)
    v_est = ego_motion(1:num_frames, 1);
    w_est = deg2rad(imuGz(1:num_frames));
    pos_gt = gpsData(1:num_frames, 1:2);
    yaw_gt = deg2rad(yawData(1:num_frames));
    pos_est = zeros(num_frames, 2); yaw_est = zeros(num_frames, 1);
    pos_est(1,:) = pos_gt(1,:); yaw_est(1) = yaw_gt(1);

    for i = 2:num_frames
        theta_prev = yaw_est(i-1);
        pos_est(i,1) = pos_est(i-1,1) + v_est(i-1)*cos(theta_prev)*dt;
        pos_est(i,2) = pos_est(i-1,2) + v_est(i-1)*sin(theta_prev)*dt;
        yaw_est(i)   = theta_prev + w_est(i-1)*dt;
    end
    pos_error = sqrt(sum((pos_est - pos_gt).^2, 2));
    ate_rmse = sqrt(mean(pos_error.^2)); ate_mean = mean(pos_error);
    ate_std = std(pos_error); ate_max = max(pos_error);
    traj_length = sum(vecnorm(diff(pos_gt),2,2));
    ratio = pos_error(end)/traj_length;
end

function [ate_rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv_track(x_est, gpsData)
    N = min(size(x_est,1), size(gpsData,1));
    pos_gt = gpsData(1:N,1:2); pos_est = x_est(1:N,1:2);
    pos_error = sqrt(sum((pos_est - pos_gt).^2, 2));
    ate_rmse = sqrt(mean(pos_error.^2)); ate_mean = mean(pos_error);
    ate_std = std(pos_error); ate_max = max(pos_error);
    traj_length = sum(vecnorm(diff(pos_gt),2,2));
    ratio = pos_error(end)/traj_length;
    figure; plot(pos_gt(:,1),pos_gt(:,2),'b-','LineWidth',2); hold on;
    plot(pos_est(:,1),pos_est(:,2),'r--','LineWidth',1.5);
    grid on; axis equal; xlabel('东向(m)'); ylabel('北向(m)');
    title(sprintf('EKF轨迹对比 ATE RMSE=%.3fm', ate_rmse));
    legend('GPS真值','EKF轨迹');
end

function lastlen = simpleProgressBar2(curr, total, lastlen)
    percent = floor(100 * curr / total);
    bar_len = 40; num_hash = floor(bar_len * percent / 100);
    num_space = bar_len - num_hash;
    bar_str = [repmat('#',1,num_hash), repmat('-',1,num_space)];
    prt = sprintf('轨迹进度: [%s] %3d%%  (%d/%d)', bar_str, percent, curr, total);
    fprintf(repmat('\b', 1, lastlen)); fprintf('%s', prt);
    lastlen = length(prt);
    if curr == total, fprintf('\n'); lastlen = 0; end
end