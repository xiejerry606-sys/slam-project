%% Load data
clear,clc,close all
datapath = 'E:\RAL_MultiSensor\2023-01-07-16-35-22\data';  % 基础路径

% ========== 加载数据 ==========
load(fullfile(datapath, 'Radar_Sync', 'radarData_front.mat'));
load(fullfile(datapath, 'Radar_Sync', 'timestamp_radar_f.mat'));
load(fullfile(datapath, 'Image', 'timestamp_rgb.mat'));

% 直接使用 timestamp_rgb
image_times = timestamp_rgb;  % 假设变量名是 timestamp_rgb

% 如果还需要读取对应的图像文件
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
% 
begin_index = radar_valid_idx(1);
end_index = radar_valid_idx(end);
% begin_index = 500;
% end_index = 1500;
saveflg = 0;
pltflg = 0;   % 1=每帧画图（关窗会报错）；0=不画图，适合批量跑轨迹/ATE

data = LoadData_MultiSensor(datapath, begin_index, end_index, 0, 0);
radarData = data.radarData_front; % [x,y,z,v,rangeInd,dopplerInd,logMag]
gpsData = data.gpsData; % [xEast,yNorth,speed,mode]
gpsSpeed = gpsData(:,3); % m/s
yawData = data.yawData; % increase anticlockwise and 0deg points to xEast
imuGz = data.gz; % deg/s

%% ===== 语义加权：从 try0228 批量对齐结果读取（先运行 run_radar_camera_alignment_batch.m） =====
use_semantic_weight = true; %修改是否使用semantic_weight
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
car_w = [2, 3, 4, 5];
dyn_w = [4, 6, 8, 10];
best_rmse = inf;

%用同一组car/dyn的组合跑完整条轨迹的所有帧
for a = 1:length(car_w)
    for b = 1:length(dyn_w)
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
        for ind = 1:numFrames
            points = radarData{ind};
   
            if use_semantic_weight
                global_radar_idx = begin_index + ind - 1;  % 对齐 mat 里是整段雷达的序号
                cam_id = cam_id_all(global_radar_idx);
            else
                cam_id = 0;
            end
            
            t_start = convertTo(datetime('now','TimeZone','Asia/Shanghai'),'posixtime');
            % estimate ego-motion 主循环
            num_frames = min([size(ego_motion,1), size(gpsData,1), length(yawData)]);
            [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r] = estimEgoMotion( ... 
               points,sensorParams,ind+begin_index-1,pltflg,prev_v,prev_gz,prev_flg, ...
               use_semantic_weight, sem, cam_id, K_cam, R_radar_to_cam, t_radar_to_cam,a,b,car_w,dyn_w);
            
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
            lastlen = simpleProgressBar2(ind, numFrames, car_w(a), dyn_w(b), lastlen);
        end 
   
        %一条轨迹的rmse
        [rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv(num_frames,imuGz,ego_motion,gpsData,yawData,dt);
        fprintf('[参数car=%.1f, dyn=%.1f] ATE RMSE=%.3f, MEAN=%.3f, STD=%.3f, MAX=%.3f, Ratio=%.4f\n',...
            car_w(a), dyn_w(b), rmse, ate_mean, ate_std, ate_max, ratio);

        if rmse < best_rmse
            best_rmse = rmse;
            best_setting = [car_w(a), dyn_w(b)];
        end

    end
end

fprintf('最好参数: car=%.1f, dyn=%.1f; RMSE=%.3f\n',best_setting(1),best_setting(2),best_rmse);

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
    estimEgoMotion(points,sensorParams,frameInd,plt,prev_v,prev_gz,prev_flg,...
    use_semantic_weight, sem, cam_id, K_cam, R_radar_to_cam, t_radar_to_cam,a,b,car_w,dyn_w)
% points: [x,y,z,v,rangeInd,dopplerInd,logSig,logNoise]

    %初始化输出%开头，补充所有输出变量的默认值。
    v = 0;
    gz = 0;
    flg = 0;  % 默认设为失败,拟合异常/点小于三个
    prev_flg = 0;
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
    
    % ========== 按点类别赋权：落在某 YOLO 框内的点，用该框类别得到 w(i) = semanticWeight(label) ==========
    % 未落框或无效投影的点保持 w=1。w 越小越易判为内点（静态），w 越大越易判为外点（动态）。
    w = ones(size(points,1), 1);
    if use_semantic_weight && ~isempty(sem) && isfield(sem, 'semantic') && cam_id > 0 && cam_id <= numel(sem.semantic)
        sem_frame = sem.semantic{cam_id};
        if isstruct(sem_frame) && isfield(sem_frame, 'bboxes') && isfield(sem_frame, 'labels')
            % 雷达点投影到相机像素 uv
            P = [points(:,1), points(:,2), points(:,3)]'; % 3xN
            Pc = R_radar_to_cam * P + t_radar_to_cam;     % 3xN
            valid_cam = Pc(3,:) > 0;
            uv = nan(size(points,1), 2);
            uv(valid_cam, 1) = K_cam(1,1) * (Pc(1,valid_cam) ./ Pc(3,valid_cam)) + K_cam(1,3);
            uv(valid_cam, 2) = K_cam(2,2) * (Pc(2,valid_cam) ./ Pc(3,valid_cam)) + K_cam(2,3);
    
            bboxes = sem_frame.bboxes; % [M,4] [x1 y1 x2 y2]
            labels = sem_frame.labels; % 来自 yolov10，可能为 cell 或其它格式
            for i = 1:size(points,1)
                ui = uv(i,1); vi = uv(i,2);
                if ~isfinite(ui) || ~isfinite(vi)
                    continue;
                end
                for k = 1:size(bboxes,1)
                    box = bboxes(k,:);
                    if ui >= box(1) && ui <= box(3) && vi >= box(2) && vi <= box(4)
                        vd = points(i,4);
                        w(i) = semanticWeight(getLabelK(labels, k),vd,a,b,car_w,dyn_w);
                        break;
                    end
                end
            end
        end
    end
    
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
    gz = -vx_r/(yr); %% rad/s, anticlockwise positive,becuz yr<0, if 雷达坐标系中yr<0, 则gz=-vx_r/yrgz>0,逆时针
    %车体参考点（≈质心）前向速度= 雷达安装点在车体坐标系下的前向速度−由于绕质心转动，在前向方向上多出来的那一部分
    v = vy_r-gz*xr; % gz：rad
    
    flg = 1;%自运动估计成功
    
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

function lbl = getLabelK(labels, k)
% 从 savemat 保存的 labels（可能为 cell 或其它）中安全取第 k 个类别名
if iscell(labels)
    lbl = labels{min(k, numel(labels))};
else
    lbl = labels(k,:);
end
if isstring(lbl), lbl = char(lbl); end
end

%语义权重
% function w = semanticWeight(label, doppler_v)
%     if isempty(label), w = 1.0; return; end
%     if isstring(label), label = char(label); end
% 
%     % 静态类别
%     if ismember(lower(label), ["building","tree","pole","traffic light"])
%         w = 0.1; return;
%     end
% 
%     % 车辆类用sigmoid平滑赋权
%     if ismember(lower(label), ["car","bus","truck"])
%         v0 = 0.2;      % 临界速度
%         alpha = 15;    % sigmoid陡峭度
%         w_min = 0.2;   % 最低权重
%         w_max = 4.0;   % 最高权重
%         w = w_min + (w_max-w_min)/(1+exp(-alpha*(abs(doppler_v)-v0)));
%         return;
%     end
% 
%     % 动态目标
%     if ismember(lower(label), ["person","bicycle","motorcycle"])
%         w = 6.0; return;
%     end
% 
%     % 其他
%     w = 1.0;
% end

%网格搜索
function w = semanticWeight(label, doppler_v,a,b,car_w,dyn_w)
    if isempty(label), w = 1.0; return; end
    if isstring(label), label = char(label); end
    % 静态类别
    if ismember(lower(label), ["building","tree","pole","traffic light"])
        w = 0.1; return;
    end

    % 车辆类
    if ismember(lower(label), ["car","bus","truck"])
        v0 = 0.2;      % 临界速度
        alpha = 15;    % sigmoid陡峭度
        w_min = 0.2;   % 最低权重
        w_max = car_w(a);   % 最高权重
        w = w_min + (w_max-w_min)/(1+exp(-alpha*(abs(doppler_v)-v0)));
        return;
    end

    % 动态目标
    if ismember(lower(label), ["person","bicycle","motorcycle"])
        w = dyn_w(b); return;
    end

    % 其他
    w = 1.0;
end

% 简化版评估
%已有数据：ego_motion, gpsData, dt，yawdata
function [ate_rmse, ate_mean, ate_std, ate_max, ratio] = evaluation_adv(num_frames,imuGz,ego_motion,gpsData,yawData,dt)
    v_est = ego_motion(1:num_frames, 1);
    w_est = deg2rad(imuGz(1:num_frames));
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
end

function lastlen = simpleProgressBar2(curr, total, carval, dynval, lastlen)
    percent = floor(100 * curr / total);
    bar_len = 40; % 进度条长度
    num_hash = floor(bar_len * percent / 100);
    num_space = bar_len - num_hash;
    bar_str = [repmat('#',1,num_hash), repmat('-',1,num_space)];
    prt = sprintf('[car=%.1f, dyn=%.1f] 轨迹进度: [%s] %3d%%  (%d/%d)', ...
        carval, dynval, bar_str, percent, curr, total);
    fprintf(repmat('\b', 1, lastlen)); % 先退掉上一行
    fprintf('%s', prt);
    lastlen = length(prt);
    if curr == total
        fprintf('\n'); %最后一帧输出后换行
        lastlen = 0;
    end
end