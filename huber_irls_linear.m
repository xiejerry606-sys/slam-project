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
