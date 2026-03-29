function data = LoadData_MultiSensor(datapath, ...
    begin_index, end_index, image_on, yawCalibConfirm)
%%% begin_index had better skip the initial rotation stage 

%%% Load Radar Data
radarData_front = importdata([datapath,'\Radar_Sync\radarData_front.mat']);
% radarData_front = importdata([datapath,'\Radar_Sync\pt_constnoise_compthr.mat']);
% radarData_front = importdata([datapath,'\Radar_Sync\pt_11_32chirps_256azimfft.mat']);
radarData_left = importdata([datapath,'\Radar_Sync\radarData_left.mat']);
radarData_right = importdata([datapath,'\Radar_Sync\radarData_right.mat']);
timestamp_radar_f = importdata([datapath,'\Radar_Sync\timestamp_radar_f.mat']);
numFrames = length(timestamp_radar_f);

radarData_front = reshape(radarData_front,numFrames,1);
radarData_left = reshape(radarData_left,numFrames,1);
radarData_right = reshape(radarData_right,numFrames,1);

%%% Load Lidar Data
%lidarDir = dir([datapath,'\Lidar_Sync\*.mat']);

%%% Load Image
if image_on == 1
    timestamp_rgb = importdata([datapath,'\Image\timestamp_rgb.mat']);
    imgList = cell(numFrames,1);
    for ind = 1:numFrames
        [~,minind] = min(abs(timestamp_rgb-timestamp_radar_f(ind)));
        imgList{ind} = [datapath,'\Image\rgb\',...
            num2str(timestamp_rgb(minind),'%.6f'),'.jpg'];
    end
end

%%% Load GPS Data
% [tstamp_fix,lat,lng,alt,lat_conv,lng_conv,alt_conv,...
% tstamp_info,speed,yaw(deg),mode,HDOP]
gpsData = importdata([datapath,'\gpsData_Sync.mat']);
% [lat,lng,speed,yaw(deg),mode]
gpsData = [gpsData(:,2:3),gpsData(:,9:11)];

%%% Load IMU Data
% [tstamp,x,y,z,w,gx,gy,gz,ax,ay,az]
imuData = importdata([datapath,'\imuData.mat']);
timestamp_imu = imuData(:,1);
imu_indices = zeros(numFrames,1);
for ind = 1:numFrames
    [~,minind] = min(abs(timestamp_imu-timestamp_radar_f(ind)));
    imu_indices(ind) = minind;
end
imuData = imuData(imu_indices,:);
eulAng = quat2eul([imuData(:,5),imuData(:,2:4)])/pi*180; % [w,x,y,z]
gz = rad2deg(imuData(:,8));
% [yaw(deg),gz(deg/s)]
imuData = [eulAng(:,1), gz];

%%% Calibrate IMU Yaw
yaw = CalibIMUyaw(imuData, gpsData(:,3:5), yawCalibConfirm);
% yaw = CalibIMUyaw1(imuData, gpsData(:,3:5));

gpsYaw = gpsData(:,4);
gpsYaw = wrapTo360(gpsYaw-90);
gpsYaw = 360-gpsYaw; 
gpsYaw(gpsYaw==360) = 0;
imuYaw = wrapTo360(imuData(:,1));

if yawCalibConfirm == 1
    figure, plot(gpsYaw,'g'), hold on
    plot(imuYaw,'b'), plot(yaw,'r')
    legend('GPS Yaw', 'IMU Yaw', 'Calibrated Yaw')
    input('若yaw角矫正没有问题，请输入回车：')
    close all
end

%%% Truncate Data
data.radarData_front = radarData_front(begin_index:end_index);
data.radarData_left = radarData_left(begin_index:end_index);
data.radarData_right = radarData_right(begin_index:end_index);
gpsData = gpsData(begin_index:end_index,:);
[xEast,yNorth] = LLA2NED(gpsData(:,1:2),gpsData(1,1:2));
data.gpsData = [xEast,yNorth,gpsData(:,3),gpsData(:,5)]; % speed,mode
data.yawData = yaw(begin_index:end_index);  % deg
data.gz = imuData(begin_index:end_index,2); % deg/s
if image_on == 1, data.imgList = imgList(begin_index:end_index); end

% add on
data.imuYaw = imuYaw(begin_index:end_index);
data.gpsYaw = gpsYaw(begin_index:end_index);
data.radar_timestamps = reshape(timestamp_radar_f(begin_index:end_index),[],1);

% eulAng: 'ZYX' - yaw, pitch, roll
pitchAng  = wrapTo360(eulAng(:,2));
rollAng = wrapTo360(eulAng(:,3));
data.imuPitch = pitchAng(begin_index:end_index);
data.imuRoll = rollAng(begin_index:end_index);

end


%%% functions
function yaw = CalibIMUyaw(imuData,gpsData,yawCalibConfirm) %#ok<*DEFNU> 
% imuData: [yaw(deg),gz(deg/s)]
% gpsData: [speed,yaw(deg),mode]
% imuYaw: increase anticlockwise
% gpsYaw: increase clockwise and 0deg points to y+ (y_north) axis

%%% conditions of calibration：
% 1. gps mode >= 4
% 2. angular veloc < 5
% 3. gps speed > 0.6
% 4. no abrupt change in yaw

numFrames = size(imuData,1);
yaw = zeros(numFrames,1);

imuYaw = imuData(:,1); % deg
gz = imuData(:,2);     % deg/s
gpsYaw = gpsData(:,2); % deg
speed = gpsData(:,1);  % m/s
mode = gpsData(:,3);   % 4 is best

% transform gpsYaw: increase anticlockwise and 0deg points to x+ axis
gpsYaw = wrapTo360(gpsYaw-90);
gpsYaw = 360-gpsYaw;
gpsYaw(gpsYaw==360) = 0;

% determine which frames to calibrate
calibFlag = zeros(numFrames,1);
winLen = 7;
for ind = winLen+1:numFrames-winLen
gz_period = gz(ind-winLen:ind+winLen);
imuYaw_period = imuYaw(ind-winLen:ind+winLen);
gpsYaw_period = gpsYaw(ind-winLen:ind+winLen);
speed_period = speed(ind-winLen:ind+winLen);
mode_period = mode(ind-winLen:ind+winLen);
if all(mode_period>=4) && ...
        all(abs(gz_period)<5) && ...
        all(speed_period>0.6) && ...
        all(abs(wrapTo180(diff(imuYaw_period)))<30) && ...
        all(abs(wrapTo180(diff(gpsYaw_period)))<30) && ...
        mean(abs(wrapTo180(diff(imuYaw_period))))<3 && ...
        mean(abs(wrapTo180(diff(gpsYaw_period))))<3 
    calibFlag(ind) = 1;
end
end
calibIndices = find(calibFlag==1);

% plot which frames to calibrate
if yawCalibConfirm == 1
    t = (1:length(gpsYaw));
    figure, plot(t,gpsYaw);
    hold on, plot(t(calibIndices),gpsYaw(calibIndices),'r*')
    legend('GPS yaw', 'Calibrated indices')
end

% calibrate IMU yaw using GPS yaw
for ind = 1:length(calibIndices)
    yawInd = calibIndices(ind);
    imuYaw_period = imuYaw(yawInd-winLen:yawInd+winLen);
    gpsYaw_period = gpsYaw(yawInd-winLen:yawInd+winLen);
    
    delyaw = mean(unwrap(gpsYaw_period,180)-unwrap(imuYaw_period,180));
    yaw(yawInd) = wrapTo360(imuYaw(yawInd)+delyaw);
    
    if ind==1
        yawDiff = wrapTo180(diff(flipud(imuYaw(1:yawInd))));
        yawDiff = flipud(cumsum(yawDiff));
        yaw(1:yawInd-1) = yaw(yawInd)+yawDiff;
    end
    
    if ind==length(calibIndices)
        yawDiff = wrapTo180(diff(imuYaw(yawInd:end)));
        yawDiff = cumsum(yawDiff);
        yaw(yawInd+1:end) = yaw(yawInd)+yawDiff;
        break
    end
    
    yawInd_next = calibIndices(ind+1);
    if yawInd_next-yawInd > 1
        yawDiff = wrapTo180(diff(imuYaw(yawInd:yawInd_next-1)));
        yawDiff = cumsum(yawDiff);
        yaw(yawInd+1:yawInd_next-1) = yaw(yawInd)+yawDiff;
    end
    
end

yaw = wrapTo360(yaw);

end


function yaw = CalibIMUyaw1(imuData,gpsData)
%%% do the same thing as CalibIMUyaw()

% imuData: [yaw(deg),gz(deg/s)]
% gpsData: [speed,yaw(deg),mode]
% imuYaw: increase anticlockwise
% gpsYaw: increase clockwise and 0deg points to y+ (y_north) axis

%%% conditions of calibration：
% 1. gps mode >= 4
% 2. angular veloc < 5
% 3. gps speed > 0.6
% 4. no abrupt change in yaw

numFrames = size(imuData,1);

imuYaw = imuData(:,1); % deg
gz = imuData(:,2);     % deg/s
gpsYaw = gpsData(:,2); % deg
speed = gpsData(:,1);  % m/s
mode = gpsData(:,3);   % 4 is best

% transform gpsYaw: increase anticlockwise and 0deg points to x+ axis
gpsYaw = wrapTo360(gpsYaw-90);
gpsYaw = 360-gpsYaw;
gpsYaw(gpsYaw==360) = 0;

compAngle = zeros(numFrames,1);
compNow = 0;
winLen = 7;

% determine compensation angle
cnt = 0;
for ind = winLen+1:numFrames-winLen
    
gz_period = gz(ind-winLen:ind+winLen);
imuYaw_period = imuYaw(ind-winLen:ind+winLen);
gpsYaw_period = gpsYaw(ind-winLen:ind+winLen);
speed_period = speed(ind-winLen:ind+winLen);
mode_period = mode(ind-winLen:ind+winLen);

if all(mode_period>=4) && ...
        all(abs(gz_period)<5) && ...
        all(speed_period>0.6) && ...
        all(abs(wrapTo180(diff(imuYaw_period)))<30) && ...
        all(abs(wrapTo180(diff(gpsYaw_period)))<30) && ...
        mean(abs(wrapTo180(diff(imuYaw_period))))<3 && ...
        mean(abs(wrapTo180(diff(gpsYaw_period))))<3 
    
    compNow = mean(unwrap(gpsYaw_period,180)-unwrap(imuYaw_period,180));
    cnt = cnt + 1;
    
    if cnt == 1
        compAngle(1:ind-1) = compNow;
    end
end

compAngle(ind) = compNow;
end

compAngle(numFrames-winLen+1:end) = compNow;
yaw = wrapTo360(imuYaw+compAngle);

end


function [x_east, y_north] = LLA2NED(latlng, latlng0)
%%% transform (lat,lng) to (x_east,y_north)

sin_lat = sind(latlng0(1));
sin_lng = sind(latlng0(2));
cos_lat = cosd(latlng0(1));
cos_lng = cosd(latlng0(2));
trans_mat = [-sin_lat * cos_lng, -sin_lng, -cos_lat * cos_lng; ...
    -sin_lat * sin_lng, cos_lng, -cos_lat * sin_lng; ...
    cos_lat, 0, -sin_lat];

re = 6367444.65712259;
lat = latlng(:,1);
lng = latlng(:,2);
sin_lat = sind(lat);
sin_lng = sind(lng);
cos_lat = cosd(lat);
cos_lng = cosd(lng);
ecef = re * [cos_lat.*cos_lng, cos_lat.*sin_lng, sin_lat];

ned = (trans_mat.'*ecef.').';
x_east = ned(:,2);
y_north = ned(:,1);

end


