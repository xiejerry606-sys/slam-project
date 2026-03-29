function x_est = run_ekf_odometry(ego_motion, gpsData, yawData, imuGz, dt, Q, R)
% 修正版：状态 [x, y, θ, gz]
% 预测：雷达 v + 雷达 gz
% 观测：IMU gz → 修正状态 gz

N = size(ego_motion, 1);
if nargin<6 || isempty(Q), Q = diag([0.01, 0.01, 0.005, 0.1]);   end
if nargin<7 || isempty(R), R = deg2rad(1)^2;                      end

x_est = zeros(N,4);               % 状态：x y θ gz
P = diag([1, 1, 0.1, 0.5]);       % 4维协方差
x0 = [gpsData(1,1), gpsData(1,2), deg2rad(yawData(1)), 0]';
x_est(1,:) = x0';

for k = 2:N
    xk_prev = x_est(k-1,:)';
    v  = ego_motion(k-1, 1);      % 雷达速度
    gz_radar = ego_motion(k-1,4); % 雷达角速度

    theta = xk_prev(3);
    gz_prev = xk_prev(4);

    % ====================== 预测步 ======================
    x_pred = [
        xk_prev(1) + v * dt * cos(theta);
        xk_prev(2) + v * dt * sin(theta);
        xk_prev(3) + gz_prev * dt;
        gz_prev                       % 角速度保持不变（零阶保持）
    ];
    
    F = eye(4);
    F(1,3) = -v * dt * sin(theta);
    F(2,3) =  v * dt * cos(theta);
    F(1,4) = 0;
    F(2,4) = 0;
    F(3,4) = dt;

    P_pred = F * P * F' + Q;

    % ====================== 观测更新 ======================
    z = deg2rad(imuGz(k-1));       % IMU 观测
    z_pred = x_pred(4);            % 预测 = 状态里的 gz（完全自洽）
    H = [0, 0, 0, 1];              % 直接观测第4状态量

    S = H * P_pred * H' + R;
    K = P_pred * H' / S;

    x_upd = x_pred + K * (z - z_pred);
    P = (eye(4) - K*H) * P_pred;

    x_est(k,:) = x_upd';
end

end