% ========== 按点类别赋权：落在某 YOLO 框内的点，用该框类别得到 w(i) = semanticWeight(label) ==========
% 未落框或无效投影的点保持 w=1。w 越小越易判为内点（静态），w 越大越易判为外点（动态）。
function [w,uv,bboxes,labels] = semantic_weight(points,use_semantic_weight,sem,cam_id,K_cam, R_radar_to_cam, t_radar_to_cam)
    w = ones(size(points,1), 1);
    uv = nan(size(points,1), 2);
    bboxes = [];      
    labels = {};
    if use_semantic_weight && ~isempty(sem) && isfield(sem, 'semantic') && cam_id > 0 && cam_id <= numel(sem.semantic)
        sem_frame = sem.semantic{cam_id};
        if isstruct(sem_frame) && isfield(sem_frame, 'bboxes') && isfield(sem_frame, 'labels')
            % 雷达点投影到相机像素 uv
            P = [points(:,1), points(:,2), points(:,3)]'; % 3xN
            Pc = R_radar_to_cam * P + t_radar_to_cam;     % 3xN
            valid_cam = Pc(3,:) > 0;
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
                        w(i) = semanticWeight_definition(getLabelK(labels, k),vd);
                        break;
                    end
                end
            end
        end
    end
end
%% 语义权重
function w = semanticWeight_definition(label, doppler_v)
    if isempty(label), w = 1.0; return; end
    if isstring(label), label = char(label); end

    % 静态类别
    if ismember(lower(label), ["building","tree","pole","traffic light","chair","fire hydrant"])
        w = 0.1; return;
    end

    % 车辆类用sigmoid平滑赋权
    if ismember(lower(label), ["car","bus","truck","bicycle","motorcycle"])
        v0 = 0.2;      % 临界速度
        alpha = 15;    % sigmoid陡峭度
        w_min = 0.2;   % 最低权重
        w_max = 5.0;   % 最高权重
        if abs(doppler_v)<v0
            w = 0.1;
        else
            w = w_min + (w_max-w_min)/(1+exp(-alpha*(abs(doppler_v)-v0)));
        end
        return;
    end

    % 动态目标
    if ismember(lower(label), "person")
        w = 8.0; return;
    end

    % 其他
    w = 1.0;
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