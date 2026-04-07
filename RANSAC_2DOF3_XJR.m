%% Load data
clear,clc,close all
datapath = 'E:\RAL_MultiSensor\2022-09-21-17-20-42\data';  % 基础路径

% ========== 加载数据 ==========
load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

% 直接使用 timestamp_rgb
image_times = timestamp_rgb;  % 假设变量名是 timestamp_rgb

% 读取对应的图像文件
img_folder = fullfile(datapath,'img_output');
img_files = dir(fullfile(img_folder, '*.jpg'));

% 验证图像数量和时间戳数量是否匹配
num_images = length(img_files);
num_timestamps = length(image_times);

if num_images ~= num_timestamps
    warning('图像数量(%d)和时间戳数量(%d)不匹配', num_images, num_timestamps);
end

radar_timestamps = timestamp_radar_f;

% ========== 找重叠段 ==========
overlap_start = max(image_times(1), radar_timestamps(1));
overlap_end = min(image_times(end), radar_timestamps(end));

img_valid_idx = find((image_times >= overlap_start) & (image_times <= overlap_end));
radar_valid_idx = find((radar_timestamps >= overlap_start) & (radar_timestamps <= overlap_end));

begin_index = radar_valid_idx(1);
end_index = radar_valid_idx(end);
saveflg = 0;
pltflg = 0;   % 1=每帧画图（关窗会报错）；0=不画图，适合批量跑轨迹/ATE

data = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
radarData = data.radarData_front; % [x,y,z,v,rangeInd,dopplerInd,logMag]
gpsData = data.gpsData; % [xEast,yNorth,speed,mode]
gpsSpeed = gpsData(:,3); % m/s
yawData = data.yawData; % increase anticlockwise and 0deg points to xEast
imuGz = data.gz; % deg/s

%% ===== 选择 =====
use_semantic_weight = true; %修改是否使用semantic_weight
tracklet = false; 
ekf = true;

%% ===== 预处理=====
alignment_mat_path = fullfile(datapath, 'radar_camera_alignment.mat');
semantic_mat_path = fullfile(datapath, 'semantic_results.mat');

sem = [];
cam_id_all = [];
K_cam = [];
R_radar_to_cam = [];
t_radar_to_cam = [];
if use_semantic_weight
    if exist(alignment_mat_path, 'file') ~= 2
        warning('radar_camera_alignment.mat 未找到，请先运行 run_radar_camera_alignment_batch.m。语义加权已关闭。');
        use_semantic_weight = false;
    else
        aln = load(alignment_mat_path);
        cam_id_all = aln.cam_id_all;  % 全序列雷达帧 -> 相机帧号（与 semantic 下标一致）
        K_cam = aln.K_cam;
        R_radar_to_cam = aln.R_radar_to_cam;
        t_radar_to_cam = aln.t_radar_to_cam;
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

% radar odometry
utils = Utils; 
sensorParams = utils.sensorParams(1);
dt = sensorParams.dt;
referPtSpeed = utils.referPtSpeed(gpsSpeed,imuGz,sensorParams);

%主函数
numFrames = length(radarData);
ego_motion = zeros(numFrames-1,5);
points_fit = cell(numFrames,1);
data_fit = cell(numFrames,1);
models_raw = zeros(numFrames,2);
run_time = zeros(numFrames,1);

prev_v = 0;      % 初始化为0
prev_gz = 0;     % 初始角速度
prev_flg = 1;    % 假设第一帧有效
lastlen = 0;

%初始化为完整strcut
% 循环外初始化（只做一次）
last_frame_info = struct(...
    'bboxes_prev',  zeros(0,4), ...  % 上一帧的框
    'labels_prev',  {{}}, ...        % 上一帧的标签
    'ids_prev',     zeros(0,1), ...  % 上一帧的trackID
    'bboxes_curr',  zeros(0,4), ...  % 当前帧的框（每帧更新）
    'labels_curr',  {{}}, ...        % 当前帧的标签（每帧更新）
    'next_track_id', 1);             % 全局递增ID计数器
tracklet_map = containers.Map('KeyType','int32','ValueType','any');

tracklet_winsz = 5;
next_track_id = 1;


%% 主循环
for ind = 1:numFrames
    points = radarData{ind};
    if isempty(points) || size(points, 2) < 3
        warning('Frame %d: points 数据为空或列数不足，跳过处理', ind);
        continue;  % 跳过当前帧
    end

    % 1. 语义赋权（获得当前帧bboxes/labels/w/uv）
    if use_semantic_weight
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

    % 2. 把当前帧检测结果塞进last_frame_info
    last_frame_info.bboxes_curr = bboxes_curr;
    last_frame_info.labels_curr = labels_curr;

    % 3. tracklet平滑
    if tracklet
        [w, point_trackids, tracklet_map, last_frame_info] = ...
            tracklet_smooth_weights(w, uv, last_frame_info, ...
                tracklet_map, tracklet_winsz, tracklet);
    end

     t_start = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');
    
    % 4. 自运动估计
    [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = ...
        estimEgoMotion(points, w, sensorParams, ...
            ind+begin_index-1, pltflg, prev_v, prev_gz);
   
    
    if flg == 1  % 只有估计成功时才更新；否则保留上一帧的v和gz。
        prev_v = v;
        prev_gz = gz;
    end
    prev_flg = flg; 
    ego_motion(ind,:) = [v,vx_r,vy_r,gz,flg]; 
    points_fit{ind} = pts_inliers;
    data_fit{ind} = data_inliers;
    models_raw(ind,:) = model;

    % disp(num2str(ind+begin_index-1,'%04d'));
    t_end = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');
    run_time(ind) = t_end-t_start;
    lastlen = simpleProgressBar2(ind, numFrames, lastlen);
end 

scale = 0.9;

if ekf == true  % 或者直接 if ekf
    x_est = run_ekf_odometry(ego_motion, gpsData, yawData,imuGz, dt, [], []);
    [rmse, ate_mean, ate_std, ate_max, ate_ratio] = evaluation_adv_track(x_est, gpsData);
else  % 这里不需要再写条件，因为不是 ekf 就是 false
    scale = 0.9;ego_motion(:,1) = ego_motion(:,1) * scale;
    [rmse, ate_mean, ate_std, ate_max, ate_ratio] = evaluation_adv(numFrames, imuGz, ego_motion, gpsData, yawData, dt);
end

fprintf('rmse=%.1f, ate_mean=%.1f ate_std=%.3f, ate_max=%.3f, ate_ratio=%.3f\n',rmse, ate_mean, ate_std, ate_max, ate_ratio);

% %保存ego_motion等变量
% save_path = 'E:\RAL_MultiSensor\2023-01-17-17-32-02\projection_data.mat';
% save(save_path, ...
%     'ego_motion', ...    % 运动参数 [v, vx, vy, gz, flg]
%     'radarData', ...     % 原始雷达点云数据
%     'numFrames');     % 总帧数         


%%% Plot results
figure; plot(run_time)
fg = figure(); subplot(1,2,1), plot(ego_motion(:,1))
hold on, plot(referPtSpeed), legend('Pred','GPS'), ylim([-1,3])
subplot(1,2,2), plot(rad2deg(ego_motion(:,4)))
hold on, plot(imuGz), legend('Pred','IMU'),ylim([-80,80])

%%% Evaluate results
vy_rmse = sqrt(mean((referPtSpeed-ego_motion(:,1)).^2)); 
fprintf('vy_rmse = %4f\n',vy_rmse);
gz_rmse = sqrt(mean((imuGz-rad2deg(ego_motion(:,4))).^2)); 
fprintf('gz_rmse = %4f\n',gz_rmse);
odom_pred = sum(abs(ego_motion(1:end-1,1))*sensorParams.dt);
odom_gpsv = sum(abs(referPtSpeed(1:end-1))*sensorParams.dt);
odom_gps = diff(gpsData(:,1:2));
odom_gps = sum(sqrt(sum(odom_gps.^2,2)));
% disp([odom_gps, odom_gpsv, odom_pred])

% record results on figs
subplot(1,2,1), title([num2str(vy_rmse,'%.3f'),' ',...
    num2str(odom_gps,'%.2f'),' ',num2str(odom_gpsv,'%.2f'),...
    ' ',num2str(odom_pred,'%.2f')])
xlabel('frames'), ylabel('vy(m/s)')
subplot(1,2,2), title(num2str(gz_rmse,'%.3f'))
xlabel('frames'), ylabel('gz(deg/s)')

%% RANSAC method
function [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = ...
    estimEgoMotion(points,w,sensorParams,frameInd,plt,prev_v,prev_gz)
% points: [x,y,z,v,rangeInd,dopplerInd,logSig,logNoise]

    %初始化输出%开头，补充所有输出变量的默认值。
    v = 0;
    gz = 0;
    flg = 0;  % 默认设为失败,拟合异常/点小于三个
    pts_inliers = [];
    data_inliers = [];
    model = [0,0];
    vx_r = 0;
    vy_r = 0;

    %预处理前筛选
    if size(points,1)<3 %RANSAC至少需要3个点来拟合一条正弦曲线
        return
    end
    
    % TODO: Calibrate Doppler velocity
    points(:,4) = points(:,4)*0.96;
    
    %%% sensor configuration
    coords_r = sensorParams.radar_f(1:2); % 雷达在车体坐标系里面的安装位置[x,y] 0.0066m，-0.4350m
    radar_alpha = sensorParams.radar_f(4); % deg 雷达坐标系和车体坐标系的角度差(雷达安装偏航角）
    
    %%% Preproc data
    % filter according to the height
    points= points(points(:,3)>-1.5 & points(:,3)<3,:);
    % dbscan clustering
    [clusterind,~] = DBSCAN(points(:,1:2),0.5,5);
    points = points(clusterind~=0,:);
    % remove points with tiny y
    points = points(points(:,2)>0.3,:);
    
    x = points(:,1);
    y = points(:,2);
    z = points(:,3);
    cos_phi = sqrt(x.^2+y.^2)./sqrt(x.^2+y.^2+z.^2);
    v_xy = -points(:,4)./cos_phi; % -vd
    thet = asin(x./sqrt(x.^2+y.^2));

    % remove invalid points
    validInd = ~isnan(v_xy) & ~isnan(thet) & ~isinf(v_xy) & ~isinf(thet);
    v_xy = v_xy(validInd);
    thet = thet(validInd);
    points = points(validInd,:);
    w = w(validInd);
    data = [thet, v_xy, w];
    
    %预处理后筛选
    if size(points,1)<3
        v = 0; gz = 0; flg = 0; pts_inliers = []; data_inliers = [];
        return
    end
    
    %%% RANSAC
    sampleSize = 3; 
    maxDistance = 0.02;
    
    % fit model
    function y = myfun(c,x) % vy*cos(thet)+vx*sin(thet)=-vd
    y = c(1)*cos(x-c(2));
    end
    
    % initial values
    H = [cos(data(:,1)),sin(data(:,1))]; % least squares
    a = (H'*H)\(H'*data(:,2));
    c0 = [norm(a),atan2(a(2),a(1))];
    
    % fit function
    options = optimoptions('lsqcurvefit','Display','none');
    fitSinFcn = @(data)lsqcurvefit(@myfun,c0,data(:,1),data(:,2),[],[],options);
    % distance evaluation：data(:,3)=w，加权残差 w*residual^2 → 静态(w小)易成内点，动态(w大)易成外点
    evalSinFcn = @(model,data)data(:,3).*sum((data(:,2)-myfun(model,data(:,1))).^2,2);
    [~,inlierIdx] = ransac(data,fitSinFcn,evalSinFcn,sampleSize,maxDistance);
    
    %RANSAC失败之后
    if numel(inlierIdx) < 3   
        flg = 0;
        v = prev_v; gz = prev_gz;
        return;
    end

    data_inliers = data(inlierIdx,:);
    pts_inliers = points(inlierIdx,:);
    
    %%% least squares using inliers
    H = [cos(data_inliers(:,1)),sin(data_inliers(:,1))];
    a = (H'*H)\(H'*data_inliers(:,2));
    model = [norm(a),atan2(a(2),a(1))];
    
    %%% radar velocity
    % vy_r*cos(thet)+vx_r*sin(thet)=-vd
    % thet: radar x- axis points to -pi/2 and radar x+ axis points to +pi/2
    % vx_r>0 when points to radar x+ axis; vy_r>0 when points to radar y+ axis
    
    % if model(1) < 0
    %     model(1) = -model(1);
    %     model(2) = wrapToPi(model(2)+pi);
    % end
    
    %雷达点在自身坐标系下的速度
    vx_r_tmp = model(1)*sin(model(2)); 
    vy_r_tmp = model(1)*cos(model(2));
    %雷达点在车体坐标系下的速度
    %%% tform radar velocity to platform coords sys
    vx_r = cosd(radar_alpha)*vx_r_tmp-sind(radar_alpha)*vy_r_tmp;
    %雷达安装位置这个点，在车体坐标系下的 y 向（前向）速度
    vy_r = sind(radar_alpha)*vx_r_tmp+cosd(radar_alpha)*vy_r_tmp;
    
    %%% body motion
    % omega*d * |yr|/d = vx_radar (omega is gz(rad/s))
    % omega*d * xr/d + vy_body = vy_radar
    % omega>0 when yaw increases anticlockwise; vy_body>0 when points forward
    % d is the distance between radar and reference point
    xr = coords_r(1); 
    yr = coords_r(2); 
    % gz：vy_r - gz * xr用雷达估计 vy_r 和gz同一次ransac做出来，可以向消
    %fallback：雷达估计，有噪声，rad/s, anticlockwise positive,becuz yr<0, if 雷达坐标系中yr<0, 则gz=-vx_r/yrgz>0,逆时针
    gz = -vx_r / yr;               
    
    % v：用IMU gz补偿安装偏心（更准确） 
    %车体参考点（≈质心）前向速度= 雷达安装点在车体坐标系下的前向速度−由于雷达偏离车心，绕质心转动，在前向方向上多出来的那一部分
    v = vy_r - gz * xr;                
    %abs(v)-abs(prev_v) > 1 || 
    % if v > 1.5 || v < -0.3
    %     v   = prev_v;   % 软回退，不直接用上帧
    %     gz = prev_gz;
    %     flg = 0;        %本帧不可靠
    %     return;
    % end
    flg = 1;
  
    %%% Plot点云图
    if plt == 1
    %   indices = points(:,1)>-2.8 & points(:,1)<0 & points(:,2)>2 & points(:,2)<4;
        clf, subplot(1,2,1)
        scatter(data(:,1),data(:,2),4,'r','filled'); hold on
        scatter(data_inliers(:,1),data_inliers(:,2),4,'b','filled')
    %   scatter(data(indices,1),data(indices,2),4,'b','filled')
        thet1 = (-pi/2:0.01:pi/2);
        v_t1 = myfun(model,thet1);
        hold on, plot(thet1,v_t1,'g','LineWidth',1.5)
        ylim([-1,3]), view(0,90), grid on
        title(num2str(frameInd))
        xlabel('azimuth (rad)'), ylabel('radial velocity (m/s)')
        
        subplot(1,2,2)
        scatter3(points(:,1),points(:,2),points(:,3),4,'r','filled')
        hold on, scatter3(pts_inliers(:,1),pts_inliers(:,2),...
            pts_inliers(:,3),4,'b','filled')
    %     hold on, scatter3(points(indices,1),points(indices,2),points(indices,3),4,'b','filled')
        xlim([-15,15]), ylim([-2,25]), view(0,90)
        xlim([-10,18]), ylim([-1,20]), view(0,90)
        xlabel('x/m'), ylabel('y/m')
        pause(1e-5)
    end
    
end

%%  简化版评估
%已有数据：ego_motion, gpsData, dt，yawdata
function [ate_rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv(num_frames,imuGz,ego_motion,gpsData,yawData,dt)
    v_est = ego_motion(1:num_frames, 1);
    w_est = deg2rad(imuGz(1:num_frames)); %直接用真值了
    pos_gt = gpsData(1:num_frames, 1:2);
    yaw_gt = deg2rad(yawData(1:num_frames));
    pos_est = zeros(num_frames, 2);
    yaw_est = zeros(num_frames, 1);
    pos_est(1,:) = pos_gt(1,:); yaw_est(1) = yaw_gt(1);

    for i = 2:num_frames
        v = v_est(i-1); w = w_est(i-1); theta_prev = yaw_est(i-1);
        dx = v * cos(theta_prev) * dt; dy = v * sin(theta_prev) * dt;
        pos_est(i,1) = pos_est(i-1,1) + dx; pos_est(i,2) = pos_est(i-1,2) + dy;
        yaw_est(i) = theta_prev + w * dt;
    end
    pos_error = sqrt(sum((pos_est - pos_gt).^2, 2));
    ate_rmse = sqrt(mean(pos_error.^2));
    ate_mean = mean(pos_error);
    ate_std = std(pos_error);
    ate_max = max(pos_error);
    traj_length = sum(vecnorm(diff(pos_gt),2,2));
    ratio = pos_error(end)/traj_length;

    % 轨迹对比
    figure('Position', [100, 100, 1200, 400]);
    plot(pos_gt(:,1), pos_gt(:,2), 'b-', 'LineWidth', 2);
    hold on;
    plot(pos_est(:,1), pos_est(:,2), 'r--', 'LineWidth', 1.5);
    grid on; axis equal;
    xlabel('东向 (m)'); ylabel('北向 (m)');
    title(sprintf('轨迹对比\nATE RMSE=%.3fm', ate_rmse));
    legend('GPS真值', '估计轨迹', 'Location', 'best');
end

function [ate_rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv_track(x_est, gpsData)
    % x_est: [N x 3] EKF输出轨迹(东、北、航向)
    % gpsData: [N x 2] 东北XY
    % yawData: [N x 1] 航向角
    N = min(size(x_est,1), size(gpsData,1));
    pos_gt = gpsData(1:N,1:2);
    pos_est = x_est(1:N,1:2);
    pos_error = sqrt(sum((pos_est - pos_gt).^2, 2));
    ate_rmse = sqrt(mean(pos_error.^2));
    ate_mean = mean(pos_error);
    ate_std = std(pos_error);
    ate_max = max(pos_error);
    traj_length = sum(vecnorm(diff(pos_gt),2,2));
    ratio = pos_error(end)/traj_length;
    % 可选画图
    figure;
    plot(pos_gt(:,1), pos_gt(:,2), 'b-', 'LineWidth', 2);
    hold on; plot(pos_est(:,1), pos_est(:,2), 'r--', 'LineWidth', 1.5);
    grid on; axis equal;
    xlabel('东向(m)'); ylabel('北向(m)');
    title(sprintf('EKF轨迹对比\nATE RMSE=%.3fm', ate_rmse));
    legend('GPS真值', 'EKF轨迹');
end

%% 进度条
function lastlen = simpleProgressBar2(curr, total, lastlen)
    percent = floor(100 * curr / total);
    bar_len = 40; % 进度条长度
    num_hash = floor(bar_len * percent / 100);
    num_space = bar_len - num_hash;
    bar_str = [repmat('#',1,num_hash), repmat('-',1,num_space)];
    prt = sprintf('轨迹进度: [%s] %3d%%  (%d/%d)', ...
  bar_str, percent, curr, total);
    fprintf(repmat('\b', 1, lastlen)); % 先退掉上一行
    fprintf('%s', prt);
    lastlen = length(prt);
    if curr == total
        fprintf('\n'); %最后一帧输出后换行
        lastlen = 0;
    end
end



