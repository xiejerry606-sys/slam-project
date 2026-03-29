function utils = Utils
utils.sensorParams = @SensorParams;
utils.plot3radars_g = @plot3radars_global;
utils.referPtSpeed = @tfGPSspeed2ReferPt;
utils.lidarpts2radarsys = @tfLidarPtsToRadarSys;
utils.radarSpeed = @radarSpeed;
utils.procFitData = @proc_fit_data;
utils.procFitData1 = @proc_fit_data1;
utils.estimV_LS = @estimV_LS;
utils.estimV_refineZ_1DOF = @estimV_refineZ_1DOF;
utils.refineZ_1DOF = @refineZ_1DOF;
end


function params = SensorParams(~)
% coord system: (origin is the reference point)
% origin: midpoint of front wheels; y+ points forward; x+ points right
% the directions of lidar axes are aligned with above coord system
% where lidar y+ is platform x- and lidar x+ is platform y+
%
% h: height above the ground
% alpha: 0 deg points to y+ axis and increase anticlockwise

% lidar
params.lidar = [[-0.375,-48.8,74.5]/100,90]; % [x,y,h,alpha(deg)]

% radarf_to_lidar: lidar_pts = R * radarf_pts + T'
% R_radarf_to_lidar = [-0.013746383632443, 0.999905514004713, 0;
%          -0.999905514004713, -0.013746383632443, 0;
%           0, 0, 1.000000000000000];
% T_radarf_to_lidar = [0.073, -0.0103, 0.137];
% delpos = [-T_radarf_to_lidar(2),T_radarf_to_lidar(1),T_radarf_to_lidar(3)];
% delang = rotm2eul(R_radarf_to_lidar);
% radarf_alpha = params.lidar(4)+rad2deg(delang(1));
% params.radar_f = [params.lidar(1:3)+delpos, radarf_alpha];

% refer to \Odometry\Scripts\WhyHigherSpeed\TryExtrinsicParams.m
params.radar_f = [0.0066 -0.4350 0.8820 0.70]; % [x,y,h,alpha(deg)]

% radarl_to_lidar: lidar_pts = R * radarl_pts + T'
radarl_alpha = 90;
T_radarl_to_lidar = [0.0340, 0.12625, -0.20];
delpos = [-T_radarl_to_lidar(2),T_radarl_to_lidar(1),T_radarl_to_lidar(3)];
params.radar_l = [params.lidar(1:3)+delpos, radarl_alpha];
% params.radar_l = [[-13,-45.4]/100,params.lidar(3)-0.2,radarl_alpha];

% radarr_to_lidar: lidar_pts = R * radarr_pts + T'
radarr_alpha = -90;
T_radarr_to_lidar = [0.165, -0.12375, -0.20];
delpos = [-T_radarr_to_lidar(2),T_radarr_to_lidar(1),T_radarr_to_lidar(3)];
params.radar_r = [params.lidar(1:3)+delpos, radarr_alpha];
% params.radar_r = [[12,-32.3]/100,params.lidar(3)-0.2,radarr_alpha];

% GPS
params.gps = [-5.3,-25.8]/100;

% radar frame rate
params.dt = 1/10;

end


function plot3radars_global(points_f,points_l,points_r,sensorParams)
% plot points of three radars in platform coord system
clf, hold on

if size(points_f,2) > 3
    params_f = sensorParams.radar_f; % [x,y,h,alpha(deg)]
    R = [cosd(params_f(4)),sind(params_f(4));...
        -sind(params_f(4)),cosd(params_f(4))];
    points_f(:,1:2) = points_f(:,1:2)*R;
    points_f(:,1:3) = points_f(:,1:3)+params_f(1:3);
    scatter3(points_f(:,1),points_f(:,2),points_f(:,3),4,'b','filled')
end

if size(points_l,2) > 3
    params_l = sensorParams.radar_l;
    R = [cosd(params_l(4)),sind(params_l(4));...
        -sind(params_l(4)),cosd(params_l(4))];
    points_l(:,1:2) = points_l(:,1:2)*R;
    points_l(:,1:3) = points_l(:,1:3)+params_l(1:3);
    scatter3(points_l(:,1),points_l(:,2),points_l(:,3),4,'r','filled')
end

if size(points_r,2) > 3
    params_r = sensorParams.radar_r;
    R = [cosd(params_r(4)),sind(params_r(4));...
        -sind(params_r(4)),cosd(params_r(4))];
    points_r(:,1:2) = points_r(:,1:2)*R;
    points_r(:,1:3) = points_r(:,1:3)+params_r(1:3);
    scatter3(points_r(:,1),points_r(:,2),points_r(:,3),4,'g','filled')
end

axis equal, xlim([-20,20]), ylim([-20,20]), view(0,90)

end


function referPtSpeed = tfGPSspeed2ReferPt(gpsSpeed,imuGz,sensorParams)
% calculate vy at reference point according to GPS speed
% imuGz: deg/s
% sensorParams: retVal of SensorParams()

gps_x = sensorParams.gps(1);
gps_y = sensorParams.gps(2);

% velocity at GPS position
% gpsv_x = gz * (-gps_y)
% gpsv_y = v + gz * gps_x
% where v is vy at reference point
% gps_x^2 + gps_y^2 = gpsSpeed^2

gpsv_x = deg2rad(imuGz)*(-gps_y);
gpsv_y2 = gpsSpeed.^2-gpsv_x.^2;
gpsv_y2(gpsv_y2<0) = 0; % tolerate certain errors

gpsv_y = sqrt(gpsv_y2); % assume that gps_y >= 0
referPtSpeed = gpsv_y-deg2rad(imuGz)*gps_x;

end


function lidarpts_r = tfLidarPtsToRadarSys(lidarpts,sensorParams)
% tform lidar points to front radar coordinate system
lidar_params = sensorParams.lidar; % [x,y,h,alpha(deg)]
radar_params = sensorParams.radar_f;

delalpha = lidar_params(4)-radar_params(4);
lidarpts_r = lidarpts;
R = [cosd(delalpha),sind(delalpha);
    -sind(delalpha),cosd(delalpha)];

lidarpts_r(:,1:2) = lidarpts_r(:,1:2)*R;
lidarpts_r(:,3) = lidarpts_r(:,3)+lidar_params(3)-radar_params(3);

delvec = reshape(lidar_params(1:2)-radar_params(1:2),2,1);
% 0deg points to y+ axis and increase counterclockwise
xthet_r = radar_params(4)-90;
ythet_r = radar_params(4);
% make 0deg point to x+ axis
xthet_r = xthet_r+90;
ythet_r = ythet_r+90;
xvec_r = [cosd(xthet_r),sind(xthet_r)];
yvec_r = [cosd(ythet_r),sind(ythet_r)];

deltax = xvec_r*delvec;
deltay = yvec_r*delvec;
lidarpts_r(:,1:2) = lidarpts_r(:,1:2)+[deltax,deltay];

end


function [vx,vy] = radarSpeed(gpsSpeed,imuGz,sensorParams)
% Calculate vx and vy under radar coordsys
radar_ext = sensorParams.radar_f;
referPtSpeed = tfGPSspeed2ReferPt(gpsSpeed,imuGz,sensorParams);

imuGz = deg2rad(imuGz);
vx = imuGz*(-radar_ext(2));
vy = imuGz*radar_ext(1)+referPtSpeed;

end


function [data,points] = proc_fit_data(points)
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
data = [thet,v_xy];
end


function [data,points,validInd] = proc_fit_data1(points)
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
data = [thet,v_xy];
end


function model = estimV_LS(points)
[data_fit,~] = proc_fit_data(points);
H = [cos(data_fit(:,1)),sin(data_fit(:,1))];
a = (H'*H)\(H'*data_fit(:,2));
model = [norm(a),atan2(a(2),a(1))];
if model(1) < 0
    model(1) = -model(1);
    model(2) = wrapToPi(model(2)+pi);
end
end


function [v_opt,z_opt,zVar] = estimV_refineZ_1DOF(points,v2refine)
vd = points(:,4);
R = sqrt(sum(points(:,1:3).^2,2));
x_refine = points(:,1);

zVar = zeros(length(v2refine),1);
zMiu = zeros(length(v2refine),1);

for ind = 1:length(v2refine)
    v = v2refine(ind);
    y_refine = -vd.*R./v; % vd = -vy*y/R
    z_refine2 = R.^2-x_refine.^2-y_refine.^2;
    if sum(z_refine2>=0)/length(z_refine2) > 0.8
        z_refine = sign(points(z_refine2>=0,3)).*...
            sqrt(z_refine2(z_refine2>=0));
        zVar(ind) = var(z_refine);
        zMiu(ind) = mean(z_refine);
    else
        zVar(ind) = 1e5;
    end
end

[~,minind] = min(zVar);
v_opt = v2refine(minind);
z_opt = zMiu(minind);

end


function [z_refine2,y_refine] = refineZ_1DOF(points,vy)
vd = points(:,4);
R = sqrt(sum(points(:,1:3).^2,2));
y_refine = -vd.*R./vy; % vd = -vy*y/R
x_refine = points(:,1);
z_refine2 = R.^2-x_refine.^2-y_refine.^2;
end


