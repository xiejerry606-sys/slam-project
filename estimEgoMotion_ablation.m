function [v,gz,flg,pts_inliers,data_inliers,model,vx_r,vy_r,dbg] = ...
    estimEgoMotion_ablation(points, w, sensorParams, frameInd, plt, prev_v, prev_gz, cfg)
% cfg fields (0/1):
%   cfg.huber
%   cfg.hard
%   cfg.soft
%   cfg.hampel
%   cfg.ema
%
% dbg: debug struct for analysis

    % ---------- 默认输出 ----------
    v=prev_v; gz=prev_gz; flg=0;
    pts_inliers=[]; data_inliers=[]; model=[0,0]; vx_r=0; vy_r=0;
    dbg = struct('v_raw',NaN,'v_tmp',NaN,'v_after_hard',NaN,'v_after_soft',NaN,'v_after_hampel',NaN,'v_after_ema',NaN,...
                 'okHuber',false,'num_inliers',0);

    if size(points,1) < 3, return; end

    % ---------- 预处理 ----------
    points(:,4) = points(:,4) * 0.96;  % Doppler标定
    coords_r    = sensorParams.radar_f(1:2);
    radar_alpha = sensorParams.radar_f(4);

    points = points(points(:,3)>-1 & points(:,3)<3, :);    % 高度滤波
    [clusterind,~] = DBSCAN(points(:,1:2), 0.5, 5);
    points = points(clusterind~=0, :);                      % 去噪
    points = points(points(:,2)>0.3, :);                    % 去近点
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
    dbg.num_inliers = numel(inlierIdx);

    % ---------- 拟合：Huber 或 LS ----------
    th = data_inliers(:,1);
    yv = data_inliers(:,2);
    ww = data_inliers(:,3);

    % v_xy ≈ a1*cos(th) + a2*sin(th)
    H = [cos(th), sin(th)];

    if cfg.huber == 1
        [a_fit, okHuber] = huber_irls_linear(th, yv, ww);
        dbg.okHuber = okHuber;
        if ~okHuber, return; end
    else
        W = diag(ww);
        a_fit = (H' * W * H) \ (H' * W * yv);
    end

    model    = [norm(a_fit), atan2(a_fit(2), a_fit(1))];
    vx_r_tmp = model(1)*sin(model(2));
    vy_r_tmp = model(1)*cos(model(2));
    vx_r = cosd(radar_alpha)*vx_r_tmp - sind(radar_alpha)*vy_r_tmp;
    vy_r = sind(radar_alpha)*vx_r_tmp + cosd(radar_alpha)*vy_r_tmp;

    xr = coords_r(1); yr = coords_r(2);
    gz    = -vx_r / yr;
    v_raw = vy_r - gz * xr;
    dbg.v_raw = v_raw;

    % ---------- 抖动抑制链路 ----------
    v_out = v_raw;

    % 维护历史（用于 soft/hampel）
    persistent v_hist v_med_buf
    if isempty(v_hist),    v_hist    = []; end
    if isempty(v_med_buf), v_med_buf = []; end
    v_hist = [v_hist; v_raw];
    if numel(v_hist) > 60, v_hist(1) = []; end

    % (1) hard jump
    if cfg.hard == 1
        dv_hard = 1.0;
        if abs(v_raw - prev_v) > dv_hard || v_raw > 1.5 || v_raw < -0.1
            % 视为无效
            v = prev_v; gz = prev_gz; flg = 0;
            return;
        end
    end
    dbg.v_after_hard = v_out;

    % (2) soft clamp
    if cfg.soft == 1
        M       = 15;          % 历史窗口长度（取最近15帧速度）
        k_sigma = 3.0;         % 标准差倍数，定义“异常跳变”阈值
        dv_floor = 0.02;       % 最小允许速度变化量（防止完全卡死）
        dv_ceil  = 0.15;       % 最大允许速度变化量（防止过度限制）

        recent  = v_hist(max(1, end-M+1):end);  % 取最近M帧速度历史（避免索引越界）
        dv_soft = k_sigma * std(recent);        % 阈值 = 3倍历史速度标准差（3σ原则）
        dv_soft = min(max(dv_soft, dv_floor), dv_ceil);  % 把阈值钳在 [0.02, 0.15] 之间

        if abs(v_out - prev_v) > dv_soft
            %把v_out限制在 prev_v ± dv_soft 范围内，只允许最多dv_soft的变化，保留原来的方向
            v_out = prev_v + sign(v_out - prev_v) * dv_soft;
        end
    end
    dbg.v_after_soft = v_out;

    flg = 1;

    % (3) Hampel
    if cfg.hampel == 1
        v_med_buf = [v_med_buf; v_out];
        if numel(v_med_buf) > 7, v_med_buf(1) = []; end
        v_med = median(v_med_buf);
        v_mad = median(abs(v_med_buf - v_med)) + 1e-6; % MAD
        if abs(v_out - v_med) > 3 * v_mad
            v_out = v_med;
        end
    end
    dbg.v_after_hampel = v_out;

    % (4) EMA
    if cfg.ema == 1
        delta_v = abs(v_out - prev_v);
        alpha_ema = 0.3 + 0.5 * exp(-delta_v / 0.2);
        v_out = alpha_ema * prev_v + (1 - alpha_ema) * v_out;
    end
    dbg.v_after_ema = v_out;

    v = v_out;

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