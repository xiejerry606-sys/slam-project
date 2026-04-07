%% Load data
clear,clc,close all
datapath = 'E:\RAL_MultiSensor\2022-09-21-17-35-50\data';

load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

image_times = timestamp_rgb;
img_folder  = fullfile(datapath,'img_output');
img_files   = dir(fullfile(img_folder, '*.jpg'));
if length(img_files) ~= length(image_times)
    warning('图像数量(%d)和时间戳数量(%d)不匹配', length(img_files), length(image_times));
end

radar_timestamps = timestamp_radar_f;
overlap_start = max(image_times(1),    radar_timestamps(1));
overlap_end   = min(image_times(end),  radar_timestamps(end));
radar_valid_idx = find(radar_timestamps >= overlap_start & radar_timestamps <= overlap_end);
begin_index = radar_valid_idx(1);
end_index   = radar_valid_idx(end);

pltflg = 0;
data      = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
radarData = data.radarData_front;
gpsData   = data.gpsData;
gpsSpeed  = gpsData(:,3);
yawData   = data.yawData;
imuGz     = data.gz;

%% ===== 开关 =====
use_semantic_weight = true;
ekf = false;

%% ===== 语义加权预处理 =====
alignment_mat_path = fullfile(datapath, 'radar_camera_alignment.mat');
semantic_mat_path  = fullfile(datapath, 'semantic_results.mat');
sem=[]; cam_id_all=[]; K_cam=[]; R_radar_to_cam=[]; t_radar_to_cam=[];

if use_semantic_weight
    if exist(alignment_mat_path,'file') ~= 2
        warning('alignment mat未找到，语义加权关闭'); use_semantic_weight=false;
    else
        aln=load(alignment_mat_path);
        cam_id_all=aln.cam_id_all; K_cam=aln.K_cam;
        R_radar_to_cam=aln.R_radar_to_cam; t_radar_to_cam=aln.t_radar_to_cam;
    end
    if use_semantic_weight && exist(semantic_mat_path,'file')==2
        sem=load(semantic_mat_path);
    else
        warning('semantic mat未找到，语义加权关闭'); use_semantic_weight=false;
    end
end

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

%% ===== 主循环 =====
for ind = 1:numFrames
    points = radarData{ind};
    if isempty(points) || size(points,2) < 3
        continue;
    end

    % 语义赋权
    if use_semantic_weight && ~isempty(sem) && isfield(sem,'semantic')
        global_radar_idx = begin_index + ind - 1;
        cam_id = cam_id_all(global_radar_idx);
        [w, ~, ~, ~] = semantic_weight(points, use_semantic_weight, sem, ...
                        cam_id, K_cam, R_radar_to_cam, t_radar_to_cam);
    else
        w = ones(size(points,1), 1);
    end

    t_start = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');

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

    t_end = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');
    run_time(ind) = t_end - t_start;
    lastlen = simpleProgressBar2(ind, numFrames, lastlen);
end

% 在主循环结束后加这一行
bias = mean(ego_motion(:,1)) - mean(referPtSpeed);


%% ===== EKF =====
if ekf
    pos_est = run_ekf_odometry(ego_motion, gpsData, yawData, imuGz, dt, [], [], true); % Nx3
    [rmse,ate_mean,ate_std,ate_max,ate_ratio] = evaluation_adv_track(pos_est, gpsData);
else
    [rmse,ate_mean,ate_std,ate_max,ate_ratio, pos_est] = ...
        evaluation_adv(numFrames, imuGz, ego_motion, gpsData, yawData, dt); % 返回Nx2
    % 为了和后面统一（按3列访问），补一列yaw
    pos_est = [pos_est, zeros(size(pos_est,1),1)];
end
figure;
plot(pos_gt(:,1),pos_gt(:,2),'b-','LineWidth',2); hold on
plot(pos_est(:,1),pos_est(:,2),'r--','LineWidth',1.5)
grid on; axis equal;
xlabel('东向(m)'); ylabel('北向(m)');
title(sprintf('轨迹对比  ATE RMSE=%.3fm',rmse));
legend('GPS真值','估计轨迹');
fprintf('rmse=%.3f, ate_mean=%.3f, ate_std=%.3f, ate_max=%.3f, ate_ratio=%.3f\n',...
        rmse, ate_mean, ate_std, ate_max, ate_ratio);

%% ===== 画图 =====
figure;
subplot(1,2,1), plot(ego_motion(:,1)); hold on, plot(referPtSpeed);
legend('Pred','GPS'); ylim([-1,3]); xlabel('frames'); ylabel('vy(m/s)');
subplot(1,2,2), plot(rad2deg(ego_motion(:,4))); hold on, plot(imuGz);
legend('Pred','IMU'); ylim([-80,80]); xlabel('frames'); ylabel('gz(deg/s)');

vy_rmse = sqrt(mean((referPtSpeed - ego_motion(:,1)).^2));
gz_rmse = sqrt(mean((imuGz - rad2deg(ego_motion(:,4))).^2));
fprintf('vy_rmse=%.4f,  gz_rmse=%.4f\n', vy_rmse, gz_rmse);
%% ========================================================
%  核心函数：RANSAC + 自适应Huber + 三层抖动抑制

function [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = ...
        estimEgoMotion(points, w, sensorParams, frameInd, plt, prev_v, prev_gz)

    % ---------- 默认输出 ----------
    v=prev_v; gz=prev_gz; flg=0;
    pts_inliers=[]; data_inliers=[]; model=[0,0]; vx_r=0; vy_r=0;

    if size(points,1) < 3, return; end

    % ---------- 预处理 ----------
    points(:,4) = points(:,4) * 0.96;                        % Doppler标定
    coords_r    = sensorParams.radar_f(1:2);
    radar_alpha = sensorParams.radar_f(4);

    points = points(points(:,3)>-1 & points(:,3)<3, :);    % 高度滤波
    [clusterind,~] = DBSCAN(points(:,1:2), 0.5, 5);
    points = points(clusterind~=0, :);                        % 去噪
    points = points(points(:,2)>0.3, :);                      % 去近点
    if size(points,1) < 3, return; end

    % ---------- 计算径向速度/方位角 ----------
    x=points(:,1); y=points(:,2); z=points(:,3);
    cos_phi = sqrt(x.^2+y.^2) ./ sqrt(x.^2+y.^2+z.^2);
    v_xy    = -points(:,4) ./ cos_phi;
    thet    = asin(x ./ sqrt(x.^2+y.^2));

    valid = ~isnan(v_xy)&~isnan(thet)&~isinf(v_xy)&~isinf(thet);
    v_xy=v_xy(valid); thet=thet(valid);
    points=points(valid,:); w=w(valid);
    data = [thet, v_xy, w];
    if size(data,1) < 3, return; end

    % ---------- RANSAC ----------
    myfun = @(c,x) c(1)*cos(x - c(2));
    H0 = [cos(data(:,1)), sin(data(:,1))];
    a0 = (H0'*H0)\(H0'*data(:,2));
    c0 = [norm(a0), atan2(a0(2),a0(1))];

    opts       = optimoptions('lsqcurvefit','Display','none');
    fitSinFcn  = @(d) lsqcurvefit(@(c,x)myfun(c,x), c0, d(:,1), d(:,2), [], [], opts);
    evalSinFcn = @(mdl,d) d(:,3) .* (d(:,2) - myfun(mdl,d(:,1))).^2;

    [~, inlierIdx] = ransac(data, fitSinFcn, evalSinFcn, 3, 0.02);
    if numel(inlierIdx) < 3, return; end

    data_inliers = data(inlierIdx,:);
    pts_inliers  = points(inlierIdx,:);

    % ---------- 自适应Huber拟合（替代普通最小二乘） ----------
    % 用内点数据本身的MAD自动决定Huber阈值delta
    % → delta大：接近最小二乘；delta小：更抗离群点
    % → 用MAD自适应：噪声大时delta自动放大，安静场景delta收紧
    [a_huber, okHuber] = huber_irls_linear(data_inliers(:,1), ...
                                            data_inliers(:,2), ...
                                            data_inliers(:,3));
    if ~okHuber, return; end

    model    = [norm(a_huber), atan2(a_huber(2), a_huber(1))];
    vx_r_tmp = model(1)*sin(model(2));
    vy_r_tmp = model(1)*cos(model(2));
    vx_r = cosd(radar_alpha)*vx_r_tmp - sind(radar_alpha)*vy_r_tmp;
    vy_r = sind(radar_alpha)*vx_r_tmp + cosd(radar_alpha)*vy_r_tmp;

    xr = coords_r(1); yr = coords_r(2);
    gz    = -vx_r / yr;
    v_raw = vy_r - gz * xr;
   
    %  三层抖动抑制（只处理 v，gz通过EKF的IMU观测修正）
    % --- 滑窗历史（存v_raw，不是prev_v，防止滑窗"冻结"）---
    persistent v_hist v_med_buf
    if isempty(v_hist),    v_hist    = []; end
    if isempty(v_med_buf), v_med_buf = []; end
    v_hist = [v_hist; v_raw];
    if numel(v_hist) > 60, v_hist(1) = []; end

    % ------【第一层】硬跳变：单帧变化过大直接回退-----------
    % 意义：过滤明显不合理的单帧突变（如RANSAC偶发错误模型）
    dv_hard = 1.0;  % 单帧最大允许变化量(m/s)，根据平台最大加速度设定
    if abs(v_raw - prev_v) > dv_hard || v_raw >1.5 || v_raw<-0.1
        % 直接回退，不更新
        v = prev_v; gz = prev_gz; flg = 0;
        return;
    end

    % ------【第二层】动态软限幅：根据历史波动自适应----------
    % 意义：速度稳定时收紧阈值，速度变化大时放松阈值
    % k_sigma * std(recent)：用历史波动决定"正常变化范围"
    M       = 15;    % 滑窗长度（以过去1.5秒的波动情况为参考）
    k_sigma = 3.0;   % 几倍标准差作为软阈值（3倍覆盖99.7%正常变化）
    dv_floor = 0.02; % 最小软阈值（防止阈值过小导致速度跟不上）
    dv_ceil  = 0.15; % 最大软阈值（防止阈值过大失去抑制作用）0.15~0.23

    recent   = v_hist(max(1,end-M+1):end);
    dv_soft  = k_sigma * std(recent);
    dv_soft  = min(max(dv_soft, dv_floor), dv_ceil);

    if abs(v_raw - prev_v) > dv_soft
        % 超出软阈值：限幅跟随
        % 允许向目标方向移动，但步长不超过dv_soft
        v_tmp = prev_v + sign(v_raw - prev_v) * dv_soft;
    else
        v_tmp = v_raw;
    end
    flg = 1;  % 软限幅后仍算有效帧

    % ------【第三层】Hampel极短突刺抑制--------------------
    % 意义：过滤经过前两层后仍残留的单点/双点尖峰
    v_med_buf = [v_med_buf; v_tmp];
    if numel(v_med_buf) > 7, v_med_buf(1) = []; end
    v_med = median(v_med_buf);
    v_mad = median(abs(v_med_buf - v_med)) + 1e-6;
    if abs(v_tmp - v_med) > 3 * v_mad %当前帧偏离"正常范围"超过3倍MAD，认为是尖峰
        v_tmp = v_med;  % 拉回中值
    end

    % ------【EMA】最终平滑输出----------------------------
    % 意义：让速度曲线整体更平滑，alpha越大越平滑但响应越慢
   % 自适应EMA：速度变化大时响应快，稳定时平滑强
   delta_v = abs(v_tmp - prev_v);
   alpha_ema = 0.3 + 0.5 * exp(-delta_v / 0.2);
   % delta_v小（稳定）→ alpha接近0.8，平滑强
   % delta_v大（变化）→ alpha接近0.3，响应快
   v = alpha_ema * prev_v + (1 - alpha_ema) * v_tmp;

    % ---------- 画图 ----------
    if plt == 1
        clf; subplot(1,2,1)
        scatter(data(:,1),data(:,2),4,'r','filled'); hold on
        scatter(data_inliers(:,1),data_inliers(:,2),4,'b','filled')
        thet1 = -pi/2:0.01:pi/2;
        plot(thet1, model(1)*cos(thet1-model(2)), 'g', 'LineWidth',1.5)
        ylim([-1,3]); grid on; title(num2str(frameInd))
        xlabel('azimuth(rad)'); ylabel('radial velocity(m/s)')
        subplot(1,2,2)
        scatter3(points(:,1),points(:,2),points(:,3),4,'r','filled'); hold on
        scatter3(pts_inliers(:,1),pts_inliers(:,2),pts_inliers(:,3),4,'b','filled')
        xlim([-10,18]); ylim([-1,20]); view(0,90)
        xlabel('x/m'); ylabel('y/m'); pause(1e-5)
    end
end

%% 自适应Huber IRLS（核心：delta由数据MAD自动决定；在ransac选出的内点上精确拟合，使用线性加权最小二乘，对内点里残留的噪声点进一步降权）
function [a, ok] = huber_irls_linear(theta, y, w_sem)
% 输入：
%   theta   方位角向量
%   y       径向速度向量
%   w_sem   语义权重（越小越可信）
% 输出：
%   a       拟合系数 [a1;a2]，对应 y≈a1*cos(θ)+a2*sin(θ)
%   ok      是否成功
% ============================================================
% 模型：y ≈ a1*cos(θ) + a2*sin(θ)
%   其中 a1=vy_radar, a2=vx_radar（雷达坐标系下的速度分量）
% ============================================================
    ok = false;
    if numel(y) < 3, a=[0;0]; return; end

    % --- 构造设计矩阵 ---
    % 每一行对应一个雷达点，两列分别是cos和sin分量
    X = [cos(theta), sin(theta)];  % [N×2]

    % --- 语义权重 → 置信权重 ---
    % w_sem 来自语义分割：动态目标(人/车)权重大，静态背景权重小
    % 置信权重取倒数：静态点(w_sem小) → conf大 → 在拟合中权重高
    conf = 1 ./ (w_sem + 1e-3);
    conf = conf / median(conf);  % 归一化到以1为中心，避免数值过大

    % --- 初值：加权最小二乘 ---
    % 用语义置信权重做一次普通加权最小二乘，得到迭代初始值
    % 公式：a = (X'WX)^{-1} X'Wy
    W0 = diag(conf);
    a  = (X'*W0*X) \ (X'*W0*y);

    % --- 自适应计算 Huber 阈值 delta ---
    % MAD(y) 衡量 y 本身的"典型波动幅度"
    % 噪声大的帧：MAD大 → delta大 → Huber宽松（接近最小二乘）
    % 噪声小的帧：MAD小 → delta小 → Huber严格（更抗离群点）
    % 为什么用y的MAD而不是残差MAD：
    % 初始a不准时，残差=y-Xa 受初值影响大，y的MAD更稳定
    % delta决定多大的残差才算异常
    mad_y = 1.4826 * median(abs(y - median(y))) + 1e-6;
    delta = max(0.1, min(1.5, mad_y));  % 钳位到合理范围

    maxIter = 10;   % 最大迭代次数（通常3~5次就收敛）
    epsStop = 1e-4; % 收敛判断：参数变化小于此值则停止

    % --- IRLS 迭代 ---
    for it = 1:maxIter
        r  = y - X*a;       % 当前残差：每个点偏离模型的距离

        % 残差尺度估计（用MAD而非std，对大残差点鲁棒）
        % 1.4826是修正系数，使MAD在正态分布下等价于标准差
        s  = 1.4826 * median(abs(r - median(r))) + 1e-6;

        rn = r / s;         % 标准化残差：消除量纲，方便和delta比较

        % 计算 Huber 权重
        % |rn| <= delta：正常点，权重=1（完全信任）
        % |rn| >  delta：离群点，权重=delta/|rn|（按比例降权）
        % 效果：大残差点被"软压制"，而不是完全丢弃（区别于硬阈值）
        w_h = ones(size(rn));
        idx = abs(rn) > delta;
        w_h(idx) = delta ./ abs(rn(idx));

        % 组合权重 = 语义置信权重 × Huber鲁棒权重
        % 两个权重相乘：既过滤动态目标，又过滤拟合离群点
        W     = diag(conf .* w_h);
        a_new = (X'*W*X) \ (X'*W*y);  % 更新参数

        if any(~isfinite(a_new)), return; end  % 数值异常，放弃

        % 收敛判断
        if norm(a_new - a) < epsStop
            a = a_new; ok = true; return;  % 收敛，返回成功
        end
        a = a_new;  % 继续迭代
    end
    ok = true;  % 达到最大迭代次数，返回当前结果
end

%%  评估函数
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

        % 中点yaw = 前后两帧航向的平均
        th_mid = 0.5 * (yaw_est(i-1) + yaw_est(i));

        % 中点速度 = 前后两帧速度的平均
        if i < num_frames
            v_mid = 0.5 * (v_est(i-1) + v_est(i));
        else
            v_mid = v_est(i-1);
        end

        pos_est(i,:) = pos_est(i-1,:) + v_mid * dt * [cos(th_mid), sin(th_mid)];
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

%%  假设实验，消融，找到底是速度的问题还是偏航角的问题
% 假设 referPtSpeed(gps出来的真实速度）和 yawData 与 gpsData 已经按同样索引对齐（长度相同）
N = min(numel(referPtSpeed), size(gpsData,1));
v_true = referPtSpeed(1:N);           % m/s
yaw_true = deg2rad(yawData(1:N));     % rad
dt = sensorParams.dt;

pos_sim = zeros(N,2);
pos_sim(1,:) = gpsData(1,1:2);        % 以 GPS 首帧为起点
for i = 2:N
    th = yaw_true(i-1);
    pos_sim(i,1) = pos_sim(i-1,1) + v_true(i-1)*cos(th)*dt; 
    pos_sim(i,2) = pos_sim(i-1,2) + v_true(i-1)*sin(th)*dt;
end

% 量化误差
pos_err_sim = sqrt(sum((pos_sim - gpsData(1:N,1:2)).^2,2));
fprintf('integrate vs GPS: ATE RMSE=%.3f m, end_err=%.3f m\n', sqrt(mean(pos_err_sim.^2)), pos_err_sim(end));

%第二波
v_pred = ego_motion(1:N,1);%雷达预测的速度
pos_sim_pred = zeros(N,2); pos_sim_pred(1,:) = gpsData(1,1:2);
for i=2:N
    th = yaw_true(i-1); %真实角度
    pos_sim_pred(i,1) = pos_sim_pred(i-1,1) + v_pred(i-1)*cos(th)*dt; %预测速度
    pos_sim_pred(i,2) = pos_sim_pred(i-1,2) + v_pred(i-1)*sin(th)*dt;
end

% 画对比：GPS / integrate(v_true) / integrate(v_pred) / non-ekf
figure;
plot(gpsData(1:N,1), gpsData(1:N,2), 'b-', 'LineWidth',2); hold on; %gps
plot(pos_sim(:,1), pos_sim(:,2), 'g--', 'LineWidth',1.5); %v_true
plot(pos_sim_pred(:,1), pos_sim_pred(:,2), 'm:', 'LineWidth',1.2); %v_pred
plot(pos_est(1:N,1), pos_est(1:N,2), 'r--', 'LineWidth',1.5); %no ekf or ekf
legend('GPS','int(v_{true})','int(v_{pred})','our_method');
axis equal; grid on;
% 量化误差
err_int_pred = sqrt(sum((pos_sim_pred - gpsData(1:N,1:2)).^2,2));
err_ekf = sqrt(sum((pos_est(1:N,1:2) - gpsData(1:N,1:2)).^2,2));
fprintf('int(v_pred) RMSE=%.3f, ours RMSE=%.3f\n', sqrt(mean(err_int_pred.^2)), sqrt(mean(err_ekf.^2)));

%找空的帧/重复利用上一个v_pred的帧
bad_mask = (ego_motion(:,5) == 0);
num_bad = sum(bad_mask);

d = diff([0; bad_mask; 0]);
run_starts = find(d == 1);
run_ends   = find(d == -1) - 1;
run_len    = run_ends - run_starts + 1;

if isempty(run_len)
    fprintf('bad frames: %d, max bad run: 0\n', num_bad);
else
    fprintf('bad frames: %d, max bad run: %d\n', num_bad, max(run_len));
end