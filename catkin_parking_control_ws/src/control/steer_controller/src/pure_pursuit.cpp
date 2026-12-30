#include "pure_pursuit.h"

// USB Key，只在生成发布版的时候才解注释
// #include "../../../common/Pwd_8/SoftkeyPWD.h"

PurePursuit::PurePursuit() {
  //------成员变量初始化-------------
  path_flag = false;
  target_flag = false;
  bparking_ = false;
  current_point = 0;
  change_lane_point = -1;
  former_steer_cmd = 0;
  former_reference_distance = 10;
  wheel_output_last = 0;
  target_path.poses.clear();
  target_trajectory.clear();
  inter_steer_error = 0;
  stanley_cmd = 0;
  for (int i = 0; i < STEER_ERROR_QUEUE_SIZE; i++) steer_error_queue.push(0);
  //------配置动态更改参数服务-------
  cb = boost::bind(&PurePursuit::configCallback, this, _1, _2);
  dr_srv.setCallback(cb);

  //------参数初始化-----------------
  ros::NodeHandle pnh("~");  //定义私有节点句柄，用于传递参数
  pnh.param("pure_pursuit/Min_ref_speed_", Min_ref_speed, 12.5);
  pnh.param("pure_pursuit/K_ref_0_20_", K_ref_0_20, 1.0);
  pnh.param("pure_pursuit/K_ref_20_40_", K_ref_20_40, 0.5);
  pnh.param("pure_pursuit/K_ref_40_60_", K_ref_40_60, 0.2);
  pnh.param("pure_pursuit/Kp_error_", Kp_error, 0.2);
  pnh.param("pure_pursuit/Ki_error_", Ki_error, 0.2);
  pnh.param("pure_pursuit/Kp_wheel_", Kp_wheel, 893.0);  // 893 = 15.58 * 57.3

  //初始化特殊场景下的预描距离
  pnh.param("pure_pursuit/Straight_preview_dis", straight_preview_dis_, 10.0);
  pnh.param("pure_pursuit/TurnRight_preview_dis", turnright_preview_dis_, 3.0);
  pnh.param("pure_pursuit/TurnLeft_preview_dis", turnleft_preview_dis_, 5.0);
  pnh.param("pure_pursuit/Uturn_preview_dis", uturn_preview_dis_, 3.5);
  pnh.param("pure_pursuit/Parking_preview_dis", parking_preview_dis_, 3.0);
  pnh.param("pure_pursuit/Launch_preview_dis", launch_preview_dis_, 7.0);
  pnh.param("pure_pursuit/Default_preview_dis", default_preview_dis_, 8.0);
  pnh.param("pure_pursuit/RRT_preview_dis", rrt_preview_dis_, 5.0);

  pnh.param("filter_param_", filter_param, 0.7);
  pnh.param("wheelbase_", wheelbase, 2.56);
  pnh.param("max_steering_degree", wheel_max, 430.0);  // 方向盘最大角度，单位度
  pnh.param("wheel_zero_", wheel_zero,
            0.0);  //方向盘零位，向左为正，向右为负，单位度
  pnh.param("uturn_max_steering_degree", uturn_wheel_max,
            445.0);  // uturn场景下方向盘最大角度，单位度

  std::cout << "Min_ref_speed : " << Min_ref_speed << std::endl;
  std::cout << "wheel_max : " << wheel_max << std::endl;
  std::cout << "straight_dis : " << straight_preview_dis_ << std::endl;
  std::cout << "default : " << default_preview_dis_ << std::endl;

  //------配置订阅和发布的话题-----------
  pub_steer_cmd =
      nh.advertise<cyber_msgs::steercmd>("/rock_can/steer_command", 10);
  pub_reference_pose =
      nh.advertise<geometry_msgs::PoseStamped>("reference_pose", 10);
  pub_target_pose = nh.advertise<geometry_msgs::PoseStamped>("target_pose", 10);
  pub_target_path = nh.advertise<geometry_msgs::PoseArray>("target_path", 10);
  pub_control_target_point_ = nh.advertise<visualization_msgs::MarkerArray>(
      "/visualization/control_target_point", 10);

  sub_local_trajectory = nh.subscribe(
      "/local_trajectory", 5, &PurePursuit::localTrajectoryCallback, this);
  sub_stager_mode =
      nh.subscribe("/stager_mode", 5, &PurePursuit::stagerModeCallback, this);
  sub_target =
      nh.subscribe("/stager_distance", 10, &PurePursuit::targetCallback, this);
  sub_stanley_cmd = nh.subscribe("/steer_cmd_stanley", 10,
                                 &PurePursuit::stanleyCallback, this);
  sub_pose = nh.subscribe("/localization/estimation", 1,
                          &PurePursuit::poseCallback, this);

  sub_parking_start_ =
      nh.subscribe("/parking/start", 5, &PurePursuit::StartCallback, this);
  sub_parking_finished_ = nh.subscribe("/parking/finished", 5,
                                       &PurePursuit::FinishedCallback, this);

  printf("%sNode pure_pursuit init done!\n", "\x1B[37m");
  ros::MultiThreadedSpinner spinner(4);
  spinner.spin();
}

PurePursuit::~PurePursuit() {
  printf("\n%sNode pure_pursuit shut down!\n", "\x1B[31m");
  printf("%s", "\x1B[0m");
}

void PurePursuit::StartCallback(const std_msgs::Int8ConstPtr &start_in) {
  bparking_ = true;
}

void PurePursuit::FinishedCallback(const std_msgs::BoolConstPtr &finished_in) {
  bparking_ = false;
}

void PurePursuit::stanleyCallback(
    const std_msgs::Float64::ConstPtr &stanley_in) {
  stanley_cmd = stanley_in->data;
}

void PurePursuit::stagerModeCallback(const std_msgs::Int8 mode_in) {
  stager_mode_ = mode_in.data;
}

void PurePursuit::localTrajectoryCallback(
    const cyber_msgs::LocalTrajList::ConstPtr &path_in) {
  if (path_in->points.size() == 0) return;
  target_path.header.stamp = ros::Time::now();
  target_path.header.frame_id = "world";
  target_path.poses.clear();
  target_trajectory.clear();

  geometry_msgs::Pose target_point_;

  for (auto iter = path_in->points.begin(); iter != path_in->points.end();
       iter++) {
    target_point_.position = iter->position;
    target_point_.orientation = iter->orientation;
    TrajPoint temp(target_point_, iter->mode);
    target_path.poses.push_back(target_point_);
    target_trajectory.push_back(temp);
  }

  change_lane_point = -1;
  for (int i = 0; i < target_trajectory.size() - 1; i++) {
    if (target_trajectory[i].mode == 1 &&
        target_trajectory[i + 1].mode == 9)  //寻找换道点,0000000001999999999992
    {
      change_lane_point = i;
      break;
    }
    // printf("%d",target_trajectory[i].mode);
  }

  current_point = 0;
  path_flag = true;
  target_flag = true;
  //赋值给全局保护变量
  Tmp_param tmp_localTrajectory;
  tmp_localTrajectory.tmp_change_lane_point = change_lane_point;
  tmp_localTrajectory.tmp_current_point = current_point;
  tmp_localTrajectory.tmp_target_trajectory = target_trajectory;
  global_param = tmp_localTrajectory;
  pub_target_path.publish(target_path);

  // std::cout<<"tmp_local.current
  // point:"<<tmp_localTrajectory.tmp_current_point<<" global current point:"<<
  // global_param.tmp_current_point<<std::endl;
}

void PurePursuit::targetCallback(const std_msgs::Float64 target_in) {
  stager_distance_ = target_in.data;
  target_flag = true;
}

void PurePursuit::poseCallback(
    const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in) {
  if (!path_flag || !target_flag || bparking_) return;
  Tmp_param tmp_poseCallback;
  tmp_poseCallback.tmp_current_point = global_param.tmp_current_point;
  tmp_poseCallback.tmp_change_lane_point = global_param.tmp_change_lane_point;
  tmp_poseCallback.tmp_target_trajectory = global_param.tmp_target_trajectory;

  // localization_status =
  // pose_in->status;//定位没有status信息了
  current_pose.pose = pose_in->pose;
  current_yaw = tf::getYaw(pose_in->pose.orientation);
  current_vel = pose_in->velocity.linear.x;
  current_ang = pose_in->velocity.angular.z;
  //求得上个循环转角指令与实际转角的误差
  double R_cur;
  if (current_vel < Min_ref_speed / 3.6)  //防止低速时转弯半径的计算误差过大
  {
    R_cur = 0;
    current_steer_angle = 0;
    temp_steer_error = 0;
  } else if (current_ang == 0) {
    R_cur = 0;
    current_steer_angle = 0;
    temp_steer_error = former_steer_cmd - current_steer_angle;
  } else {
    R_cur =
        current_vel / current_ang;  //向左为正，通过线速度与角速度求得转弯半径
    current_steer_angle =
        atan(wheelbase / R_cur);  //向左为正，WHEELBASE为前后轴距
    temp_steer_error = former_steer_cmd - current_steer_angle;
  }
  inter_steer_error =
      inter_steer_error + temp_steer_error -
      steer_error_queue.front();  //计算一段时间内前轮转角误差的积分值
  steer_error_queue.push(temp_steer_error);
  steer_error_queue.pop();

  //计算当前位置对应点
  double temp_dis = sqrt(
      pow(current_pose.pose.position.y -
              tmp_poseCallback
                  .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                  .point.position.y,
          2) +
      pow(current_pose.pose.position.x -
              tmp_poseCallback
                  .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                  .point.position.x,
          2));
  for (int i = tmp_poseCallback.tmp_current_point + 1;
       i < tmp_poseCallback.tmp_target_trajectory.size(); i++) {
    double next_dis =
        sqrt(pow(current_pose.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(current_pose.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2));
    if (next_dis <= temp_dis) {
      tmp_poseCallback.tmp_current_point = i;
      temp_dis = next_dis;
    } else
      break;
  }

  int further_current_point =
      tmp_poseCallback
          .tmp_current_point;  //防止由于道路拼接导致的当前点搜索出现卡住（由于折返）
  for (int i = tmp_poseCallback.tmp_current_point + 1;
       i <= tmp_poseCallback.tmp_current_point + 20; i++) {
    if (i >= tmp_poseCallback.tmp_target_trajectory.size()) break;
    double next_dis =
        sqrt(pow(current_pose.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(current_pose.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2));
    if (next_dis < temp_dis)  //使用小于可以防止通过同一个点
    {
      further_current_point = i;
      temp_dis = next_dis;
    }
  }
  if (further_current_point != tmp_poseCallback.tmp_current_point) {
    tmp_poseCallback.tmp_current_point = further_current_point;
    ROS_INFO("Use Further Current Point!");
  }
  //计算控制参考距离
  double reference_distance, special_reference_distance;
  //路段预瞄距离根据速度调整
  double current_vel_kmh = current_vel * 3.6;
  if (current_vel_kmh <= Min_ref_speed)
    reference_distance =
        (wheelbase + 1.0) + (K_ref_0_20 * Min_ref_speed - (wheelbase + 1.0)) /
                                (Min_ref_speed + 0.00001) * current_vel_kmh;
  else if (current_vel_kmh <= 20)
    reference_distance = K_ref_0_20 * current_vel_kmh;
  else if (current_vel_kmh <= 40)
    reference_distance = K_ref_0_20 * 20 + K_ref_20_40 * (current_vel_kmh - 20);
  else if (current_vel_kmh <= 60)
    reference_distance = K_ref_0_20 * 20 + K_ref_20_40 * 20 +
                         K_ref_40_60 * (current_vel_kmh - 40);
  else
    reference_distance = K_ref_0_20 * 20 + K_ref_20_40 * 20 + K_ref_40_60 * 20;
  //特殊情况再进行计算
  // --------------------不同路段不同参数，这部分到时要再定义再整-----------------------------------------
  if (stager_mode_ == 1)                                 //
    special_reference_distance = straight_preview_dis_;  //直行路口预瞄10m
  else if (stager_mode_ == 3)
    special_reference_distance = turnright_preview_dis_;  //右拐路口预瞄5m
  else if (stager_mode_ == 2)
    special_reference_distance = turnleft_preview_dis_;  //左拐路口预瞄6m
  else if (stager_mode_ == 4)
    special_reference_distance = uturn_preview_dis_;  //掉头路口预瞄2.5m
  else if (stager_mode_ == 7)
    special_reference_distance = parking_preview_dis_;  // parking预瞄3m
  else if (stager_mode_ == 8)
    special_reference_distance = launch_preview_dis_;  //发车预瞄7m
  else
    special_reference_distance = default_preview_dis_;  //未标注属性默认直行
  if (stager_mode_ == 5 || stager_mode_ == 6)
    special_reference_distance = rrt_preview_dis_;  //土路\RRT预瞄5m
  //对特殊情况进行调整
  if (stager_mode_ == 1 || stager_mode_ == 2 || stager_mode_ == 3)  //路口入点
  {
    if (reference_distance > stager_distance_)
      reference_distance = stager_distance_;
    if (reference_distance > 20) reference_distance = 20;
    if (reference_distance < special_reference_distance)
      reference_distance = special_reference_distance;
  } else if (stager_mode_ == 4 || stager_mode_ == 5 || stager_mode_ == 6 ||
             stager_mode_ == 7 ||
             stager_mode_ ==
                 8)  //其余的状态, 目前stager_mode == 9的换道状态不做特殊处理
    reference_distance = special_reference_distance;

  reference_distance =
      std::max(reference_distance, former_reference_distance - 0.25);

  reference_pose = current_pose;
  if (sqrt(
          pow(current_pose.pose.position.y -
                  tmp_poseCallback
                      .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                      .point.position.y,
              2) +
          pow(current_pose.pose.position.x -
                  tmp_poseCallback
                      .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                      .point.position.x,
              2)) > reference_distance / 10)
    reference_pose.pose =
        tmp_poseCallback
            .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
            .point;
  pub_reference_pose.publish(reference_pose);

  //计算控制目标对应点
  target_pose.header = current_pose.header;
  int target_point = tmp_poseCallback.tmp_current_point;
  temp_dis =
      abs(sqrt(pow(reference_pose.pose.position.y -
                       tmp_poseCallback.tmp_target_trajectory[target_point]
                           .point.position.y,
                   2) +
               pow(reference_pose.pose.position.x -
                       tmp_poseCallback.tmp_target_trajectory[target_point]
                           .point.position.x,
                   2)) -
          reference_distance);  //与目标距离的偏差
  for (int i = target_point + 1;
       i < tmp_poseCallback.tmp_target_trajectory.size(); i++) {
    double next_dis = abs(
        sqrt(pow(reference_pose.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(reference_pose.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2)) -
        reference_distance);  //与目标距离的偏差

    if (next_dis <= temp_dis) {
      target_point = i;
      temp_dis = next_dis;
    } else
      break;
  }

  int further_target_point =
      target_point;  //防止由于道路拼接导致的目标点搜索出现卡住（由于折返）
  for (int i = target_point + 1; i <= target_point + 20; i++) {
    if (i >= tmp_poseCallback.tmp_target_trajectory.size()) break;
    double next_dis = abs(
        sqrt(pow(reference_pose.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(reference_pose.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2)) -
        reference_distance);
    if (next_dis < temp_dis)  //使用小于可以防止通过同一个点
    {
      further_target_point = i;
      temp_dis = next_dis;
    }
  }
  if (further_target_point != target_point) {
    target_point = further_target_point;
    ROS_INFO("Use Further Target Point!");
  }

  target_pose.pose = tmp_poseCallback.tmp_target_trajectory[target_point].point;
  pub_target_pose.publish(target_pose);
  ShowTargetPoint(target_pose);

  //利用纯跟踪算法计算前轮转角
  double delta_x = target_pose.pose.position.x - current_pose.pose.position.x;
  double delta_y = target_pose.pose.position.y - current_pose.pose.position.y;
  double L = sqrt(pow(delta_x, 2) + pow(delta_y, 2));
  double alpha = atan2(delta_y, delta_x) - current_yaw;  //向左为正
  if (alpha < -M_PI) alpha += 2 * M_PI;
  if (alpha > M_PI) alpha -= 2 * M_PI;
  double R_cmd;
  if ((stager_mode_ == 7 && L <= 4) ||
      tmp_poseCallback.tmp_current_point ==
          tmp_poseCallback.tmp_target_trajectory.size() - 1 ||
      stager_mode_ == 21 ||
      stager_mode_ == 20)  //路径结束, 或者定位失效时保持直行
  {
    R_cmd = 0;
    temp_steer_cmd = 0;
    former_steer_cmd = 0;
    former_reference_distance = 5;
  } else if (L == 0 || alpha == 0) {
    R_cmd = 0;
    temp_steer_cmd = 0;
  } else {
    R_cmd = L / (2 * sin(alpha));              //向左为正
    temp_steer_cmd = atan(wheelbase / R_cmd);  //向左为正，WHEELBASE为前后轴距
  }

  //前轮转角滤波与方向盘转角计算
  if (stager_mode_ == 1 || stager_mode_ == 8 || stager_mode_ == 2 ||
      stager_mode_ == 4) {
    final_steer_cmd = temp_steer_cmd;  //路口和Uturn处不采用PI控制器
  } else {
    final_steer_cmd =
        temp_steer_cmd + Kp_error * temp_steer_error +
        Ki_error * inter_steer_error /
            STEER_ERROR_QUEUE_SIZE;  //将纯跟踪算法的计算值叠加上转向误差PI控制
  }
  final_steer_cmd =
      filter_param * final_steer_cmd +
      (1 - filter_param) * former_steer_cmd;  //对所求得的转向控制角进行低通滤波
  if (tmp_poseCallback.tmp_change_lane_point != -1 ||
      tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
              .mode == 9 ||
      tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
              .mode == 1 ||
      tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
              .mode ==
          2)  //当检测到换道点的时候、或者在换道过程中，或者在发车中限制方向盘的转速
  {
    double max_delta_wheel_output = 0.7 * 0.01745;  //转换为弧度

    if (abs(final_steer_cmd - former_steer_cmd) > 0.01 * 0.01745) {
      (final_steer_cmd - former_steer_cmd > 0)
          ? (final_steer_cmd = former_steer_cmd + max_delta_wheel_output)
          : (final_steer_cmd =
                 former_steer_cmd -
                 max_delta_wheel_output);  //一秒钟方向盘转角最大为(max_delta_wheel_output
                                           //* 100)度
    }

    former_steer_cmd = final_steer_cmd;  //更新方向盘转角
  }
  // Start & rrt & Stop change to Stanley
  if (stager_mode_ == 4) {  // Uturn 的时候放开方向盘限制
    if (final_steer_cmd > uturn_wheel_max / Kp_wheel)
      final_steer_cmd = uturn_wheel_max / Kp_wheel;
    if (final_steer_cmd < -uturn_wheel_max / Kp_wheel)
      final_steer_cmd = -uturn_wheel_max / Kp_wheel;  // Uturn限幅
  } else {
    if (final_steer_cmd > wheel_max / Kp_wheel)
      final_steer_cmd = wheel_max / Kp_wheel;
    if (final_steer_cmd < -wheel_max / Kp_wheel)
      final_steer_cmd = -wheel_max / Kp_wheel;  //限幅
  }
  // wheel_output.data = -1 * (Kp_wheel * final_steer_cmd +
  //                           wheel_zero);  // e100 左打方向盘为负，右打为正

  wheel_output.enable_auto_steer = true;
  wheel_output.is_updated = true;
  wheel_output.steer_cmd = Kp_wheel * final_steer_cmd + wheel_zero;  //向左为正

  former_steer_cmd = final_steer_cmd;
  former_reference_distance = reference_distance;

  // ROS_INFO("Pure Pursuit:\nwheelbase: %f\twheel_zero: %f\nwheel_max:
  // %f\twheel_uturn_max: %f\t",
  //          wheelbase, wheel_zero, wheel_max, uturn_wheel_max);

  ROS_INFO(
      "Pure Pursuit:\ncurrent_vel_kmh: %f\treference_distance: %f\nL: %f\ta: "
      "%f\ttemp_steer_cmd: %f\ntemp_steer_error: %f\tinter_steer_error: "
      "%f\nfinal_steer_cmd: %f\twheel_output: %f\n stager_mode: "
      "%d\tstager_distance %f",
      current_vel_kmh, reference_distance, L, alpha, temp_steer_cmd,
      temp_steer_error, inter_steer_error, final_steer_cmd,
      wheel_output.steer_cmd, stager_mode_, stager_distance_);
  std::cout << "final_steer_cmd : " << wheel_output.steer_cmd << std::endl;
  // ofstream fout;
  // fout.open("/path/to/workspace/wheeloutput.txt",ios::app);
  // if (current_steer_angle != 0)
  //    fout <<target_point<<"\t"<< L << "\t" <<alpha<<"\t"<< wheel_output.data
  //    <<"\t"<<target_pose.pose.position.x<<"\t"<<target_pose.pose.position.y<<"\t"<<current_pose.pose.position.x<<"\t"<<current_pose.pose.position.y<<"\t"<<reference_distance<<"\n";
  // fout.close();

  pub_steer_cmd.publish(wheel_output);
}

void PurePursuit::configCallback(steer_controller::pursuit_paramConfig &config,
                                 uint32_t level) {
  if (config.update_param_) {
    Min_ref_speed = config.Min_ref_speed_;
    K_ref_0_20 = config.K_ref_0_20_;
    K_ref_20_40 = config.K_ref_20_40_;
    K_ref_40_60 = config.K_ref_40_60_;
    Kp_error = config.Kp_error_;
    Ki_error = config.Ki_error_;
    filter_param = config.filter_param_;
    Kp_wheel = config.Kp_wheel_;

    config.update_param_ = false;
  }
}

void PurePursuit::ShowTargetPoint(
    const geometry_msgs::PoseStamped in_target_point) {
  visualization_msgs::MarkerArray points;
  int point_id = 0;
  visualization_msgs::Marker point;
  point.header.stamp = ros::Time::now();
  point.header.frame_id = "world";
  point.scale.x = 0.3;
  point.scale.y = 0.3;
  point.scale.z = 2.0;
  point.action = visualization_msgs::Marker::ADD;
  point.type = visualization_msgs::Marker::CYLINDER;
  point.lifetime = ros::Duration(0.2);

  point.pose.position.x = in_target_point.pose.position.x;
  point.pose.position.y = in_target_point.pose.position.y;
  point.pose.position.z = 1;
  point.color.b = 0;
  point.color.g = 1;
  point.color.r = 0;
  point.color.a = 1;
  points.markers.emplace_back(point);
  pub_control_target_point_.publish(points);
}

int main(int argc, char **argv) {
  // 只在生成发布版的时候才解注释，否则在自己电脑上无法调试
  // if(!checkUSBKey()) return 0;

  ros::init(argc, argv, "pure_pursuit");

  PurePursuit PurePursuit_obj;

  return 0;
}
