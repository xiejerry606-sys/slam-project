function [w_smooth, point_trackids, tracklet_map_out, last_frame_info] = ...
    tracklet_smooth_weights(w, uv, last_frame_info, ...
        tracklet_map_in, tracklet_winsz, use_tracklet)
% INPUT:
%   w               : [N,1] 当前帧每点语义权重
%   uv              : [N,2] 当前帧每点像素坐标
%   last_frame_info : struct，包含：
%       .bboxes_prev    上一帧检测框 [M_prev,4]
%       .labels_prev    上一帧标签   {M_prev,1}
%       .ids_prev       上一帧trackID[M_prev,1]
%       .bboxes_curr    当前帧检测框 [M_curr,4]
%       .labels_curr    当前帧标签   {M_curr,1}
%       .next_track_id  全局ID计数器
%   tracklet_map_in : containers.Map，trackid->历史权重
%   tracklet_winsz  : 滑窗长度，默认5
%   use_tracklet    : true/false

    % ===== 默认参数 =====
    if nargin < 6, use_tracklet = true; end
    if nargin < 5, tracklet_winsz = 5; end

    % ===== 默认输出 =====
    w_smooth = w;
    point_trackids = zeros(numel(w), 1);
    tracklet_map_out = tracklet_map_in;

    % ===== 取当前帧检测结果 =====
    bboxes = last_frame_info.bboxes_curr;
    labels = last_frame_info.labels_curr;
    M = size(bboxes, 1);

    % ===== 不启用tracklet：只更新prev，直接返回 =====
    if ~use_tracklet
        last_frame_info.bboxes_prev = bboxes;
        last_frame_info.labels_prev = labels;
        last_frame_info.ids_prev    = zeros(0,1);
        return;
    end

    % ===== 当前帧无检测框：更新prev为空，直接返回 =====
    if M == 0 || isempty(labels)
        last_frame_info.bboxes_prev = zeros(0,4);
        last_frame_info.labels_prev = {{}};
        last_frame_info.ids_prev    = zeros(0,1);
        return;
    end

    % ===== 确保labels是cell =====
    if ~iscell(labels)
        labels = cellstr(labels);
    end

    % ===== 步骤1：分配tracklet ID =====
    next_track_id = last_frame_info.next_track_id;
    track_ids = zeros(M, 1);

    if isempty(last_frame_info.bboxes_prev)
        % 第一帧或上帧无框：全部新分配
        track_ids = (next_track_id : next_track_id + M - 1)';
        next_track_id = next_track_id + M;
    else
        % IoU匹配上一帧
        for m = 1:M
            best_iou = 0;
            best_idx = 0;
            for n = 1:size(last_frame_info.bboxes_prev, 1)
                if strcmpi(labels{m}, last_frame_info.labels_prev{n})
                    iou = bboxIoU(bboxes(m,:), last_frame_info.bboxes_prev(n,:));
                    if iou > best_iou
                        best_iou = iou;
                        best_idx = n;
                    end
                end
            end
            if best_iou > 0.3
                track_ids(m) = last_frame_info.ids_prev(best_idx);
            else
                track_ids(m) = next_track_id;
                next_track_id = next_track_id + 1;
            end
        end
    end

    % ===== 步骤2：每个点归属track ID =====
    for i = 1:numel(w)
        if ~isfinite(uv(i,1)) || ~isfinite(uv(i,2))
            continue;
        end
        for k = 1:M
            box = bboxes(k,:);
            if uv(i,1)>=box(1) && uv(i,1)<=box(3) && ...
               uv(i,2)>=box(2) && uv(i,2)<=box(4)
                point_trackids(i) = track_ids(k);
                break;
            end
        end
    end

    % ===== 步骤3：滑窗平均赋权 =====
    for i = 1:numel(w)
        tid = point_trackids(i);
        if tid == 0, continue; end

        if isKey(tracklet_map_out, tid)
            hist_cell = tracklet_map_out(tid);
        else
            hist_cell = {};
        end

        if numel(hist_cell) < tracklet_winsz
            hist_cell{end+1} = w(i);
        else
            hist_cell = [hist_cell(2:end), {w(i)}];
        end

        tracklet_map_out(tid) = hist_cell;
        w_smooth(i) = mean(cell2mat(hist_cell));
    end

    % ===== 更新last_frame_info供下一帧 =====
    last_frame_info.bboxes_prev    = bboxes;
    last_frame_info.labels_prev    = labels;
    last_frame_info.ids_prev       = track_ids;
    last_frame_info.next_track_id  = next_track_id;
end

% ===== IoU辅助函数 =====
function score = bboxIoU(box1, box2)
    xi1 = max(box1(1), box2(1));
    yi1 = max(box1(2), box2(2));
    xi2 = min(box1(3), box2(3));
    yi2 = min(box1(4), box2(4));
    inter  = max(0, xi2-xi1+1) * max(0, yi2-yi1+1);
    area1  = (box1(3)-box1(1)+1) * (box1(4)-box1(2)+1);
    area2  = (box2(3)-box2(1)+1) * (box2(4)-box2(2)+1);
    score  = inter / (area1 + area2 - inter + eps);
end