%%  核心函数：RANSAC + 自适应Huber + 三层抖动抑制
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
