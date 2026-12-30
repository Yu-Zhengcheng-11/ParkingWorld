#include "parking/control/control.h"

#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include <ros/ros.h>
#include <tf/transform_datatypes.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Int32MultiArray.h>
#include <std_srvs/SetBool.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/PoseStamped.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "common/log.h"
#include "common/math/math_utils.h"
#include "common/params/vehicle_param.h"

#include <cmath>

void perpBisector(double x1, double y1, double x2, double y2, double &AM,
                  double &BM, double &CM) {
  double A = y2 - y1;
  double B = x2 - x1;
  double xm1 = 0.5 * (x1 + x2);
  double ym1 = 0.5 * (y1 + y2);

  double D = B * xm1 + A * ym1;
  AM = B;
  BM = A;
  CM = D;
}

double estimateKappa(geometry_msgs::PoseStamped p1,
                     geometry_msgs::PoseStamped p2,
                     geometry_msgs::PoseStamped p3) {
  // Ax+By=C
  double A1, B1, C1, A2, B2, C2;
  perpBisector(p1.pose.position.x, p1.pose.position.y, p2.pose.position.x, p2.pose.position.y, A1,
               B1, C1);
  perpBisector(p2.pose.position.x, p2.pose.position.y, p3.pose.position.x, p3.pose.position.y, A2,
               B2, C2);

  double det = A1 * B2 - A2 * B1;
  if (det == 0) {
    return 0.0;
  }

  double cx = (B2 * C1 - B1 * C2) / det;
  double cy = (A1 * C2 - A2 * C1) / det;

  double kappa = 1.0 / hypot(p1.pose.position.x - cx, p1.pose.position.y - cy);
  return kappa;
}


namespace cyberc3 {
namespace control {
Control::Control(ros::NodeHandle* nh)
    : pose_initial_flag_(false),
      nh_(nh),
      bparking_(false),
      bstop_(true),
      nearest_index_(0),
      stop_index_(std::numeric_limits<std::size_t>::max()),
      target_steer_(0.0),
      target_speed_(0.0),
      integral_speed_(0.0),
      former_steer_(0.0),
      pure_pursuit_(*nh),
      rear_feedback_(*nh),
      linear_quadratic_(*nh) {
  // Config Dynamic Reconfigure
  dr_cb = boost::bind(&Control::configCallback, this, _1, _2);
  dr_srv.setCallback(dr_cb);

  nh_->param<double>("kp_steer", kp_steer_, 0.0);
  nh_->param<double>("kp_speed", kp_speed_, 600.0);
  nh_->param<double>("ki_speed", ki_speed_, 3.0);
  nh_->param<double>("filter_param", filter_param_, 1.0);
  nh_->param<double>("steer_max", steer_max_, 500.0);  //方向盘最大角度，单位度
  // nh_->param<double>("speed_max", speed_max_, 16.6);
  nh_->param<double>("integral_speed_max", integral_speed_max_, 50);
  nh_->param<double>("stop_brake_cmd", stop_brake_cmd_, -1.0);
  nh_->param<double>("slow_brake_cmd", slow_brake_cmd_, -2.0);
  nh_->param<double>("emergency_brake_cmd", emergency_brake_cmd_, -4.0);
  nh_->param<double>("brake_ratio", brake_ratio_, -0.01);
  nh_->param<double>("deceleration", deceleration_, 0.5);
  nh_->param<double>("torque_max", torque_max_, 3000);
  nh_->param<double>("torque_min", torque_min_, 0);
  nh_->param<double>("brake_max", brake_max_, 0);
  nh_->param<double>("brake_min", brake_min_, -4.0);
  nh_->param<double>("rear_lookahead_distance", rear_lookahead_distance_, 0.0);
  rear_lookahead_distance_ = 3.5;

  nh->getParam("expect_speed", expect_speed_);
  kp_steer_ = 200.0;
  // steer_max_ = 550.0;

  pub_speed_cmd_ =
      nh_->advertise<cyber_msgs::speedcmd>("/rock_can/speed_command", 5);
  pub_brake_cmd_ =
      nh_->advertise<cyber_msgs::brakecmd>("/rock_can/brake_command", 5);
  pub_steer_cmd_ =
      nh_->advertise<cyber_msgs::steercmd>("/rock_can/steer_command", 5);


  // sub_trajectory_ = nh_->subscribe("/parking/trajectory", 5,
  sub_trajectory_ = nh_->subscribe("/e2e_traj_pred_topic", 5,
                                   &Control::TrajectoryCallback, this); // 处理轨迹
  // sub_vehicle_pose_ = nh_->subscribe("/localization/estimation", 5,
  //                                    &Control::VehiclePoseCallback, this); // 根据当前的位姿计算控制期望值
  sub_vehicle_pose_ = nh_->subscribe("/localization", 5,
                                     &Control::VehiclePoseCallback, this);
  sub_speed_ = nh_->subscribe("/rock_can/speed_feedback", 5,
                              &Control::SpeedCallback, this); // 根据底盘反馈信号计算速度控制量
  sub_steer_ = nh_->subscribe("/rock_can/steer_feedback", 5,
                              &Control::SteerCallback, this); // 根据底盘反馈信号计算方向控制量
  sub_start_ =
      nh_->subscribe("/e2e_parking/start", 5, &Control::StartCallback, this);  // 进入停车模式
  sub_finished_ =
      nh_->subscribe("/e2e_parking/finish", 5, &Control::FinishedCallback, this); // 退出停车模式

  printf("%sNode parking_control init done!\n", YELLOW);
  printf(
      "kp_steer: %g\n"
      "kp_speed: %g\n"
      "ki_speed: %g\n"
      "filter_param: %g\n"
      "steer_max: %g\n"
      "integral_speed_max: %g\n"
      "stop_brake_cmd: %g\n"
      "slow_brake_cmd: %g\n"
      "emergency_brake_cmd: %g\n"
      "brake_ratio: %g\n"
      "deceleration: %g\n"
      "rear_lookahead_distance: %g\n"
      "expect_speed: %g\n"
      "%s/--\t--\t--/\n",
      kp_steer_, kp_speed_, ki_speed_, filter_param_, steer_max_,
      integral_speed_max_, stop_brake_cmd_, slow_brake_cmd_,
      emergency_brake_cmd_, brake_ratio_, deceleration_,
      rear_lookahead_distance_, expect_speed_, WHITE);
}


void Control::StartCallback(const std_msgs::BoolConstPtr& start_in) {
  Reset();
  bparking_ = true;
  ROS_INFO("Start parking!");
}

void Control::FinishedCallback(const std_msgs::BoolConstPtr& finished_in) {
  Reset();
  bparking_ = false;
  ROS_INFO("Finish parking!");
}

void Control::Reset() {
  pose_initial_flag_ = false;
  bstop_ = true;
  nearest_index_ = 0;
  stop_index_ = std::numeric_limits<std::size_t>::max();
  target_steer_ = .0;
  target_speed_ = .0;
  integral_speed_ = .0;
  former_steer_ = .0;
  trajectory_.clear();
}

void Control::NewTrajReset() {
  pose_initial_flag_ = false;
  bstop_ = true;
  nearest_index_ = 0;
  stop_index_ = std::numeric_limits<std::size_t>::max();
  target_speed_ = .0;
  integral_speed_ = .0;
  trajectory_.clear();
}

void Control::SpeedPub(const double torque_in, const double brake_in,
                       const int gear) {
  //输出到底层的speed_cmd的取值范围是[0,5000]
  //输出到底层的brake_cmd的取值范围是[-5,0]
  cyber_msgs::speedcmd speed_msg;
  cyber_msgs::brakecmd brake_msg;
  double torque_cmd, brake_cmd;
  if (!bparking_)  {
    brake_msg.enable_auto_brake = true;
    brake_msg.deceleration = -2.0;
    speed_msg.speed_cmd = 0;  // just in case
    pub_speed_cmd_.publish(speed_msg);
    pub_brake_cmd_.publish(brake_msg);
    return;
  }
  torque_cmd = common::math::Clamp(torque_in, torque_min_, torque_max_);
  brake_cmd = common::math::Clamp(brake_in, brake_min_, brake_max_);
  speed_msg.is_updated = true;
  speed_msg.enable_auto_speed = true;
  speed_msg.speed_cmd = torque_cmd;
  speed_msg.gear = gear;
  if (fabs(brake_cmd) < 1e-3) {
    brake_msg.enable_auto_brake = false;
    brake_msg.deceleration = .0;
  } else {
    brake_msg.enable_auto_brake = true;
    brake_msg.deceleration = brake_cmd;
    speed_msg.speed_cmd = torque_min_;  // just in case 强行将速度命令设置为最小值，限制任何可能的加速行为
  }
  pub_speed_cmd_.publish(speed_msg);
  pub_brake_cmd_.publish(brake_msg);
}

void Control::SteerPub(const double steer_in) {
  if (!bparking_) return;
  cyber_msgs::steercmd steer_cmd;
  steer_cmd.steer_cmd = steer_in;  //输入为方向盘转角(deg)
  steer_cmd.enable_auto_steer = true;
  steer_cmd.is_updated = true;
  pub_steer_cmd_.publish(steer_cmd);
}

void Control::SpeedCallback(const cyber_msgs::SpeedFeedbackConstPtr& speed_in) {
  if (!bparking_) return;
  double feedback_speed = speed_in->speed_cms / 100.0;  // cm/s -> m/s
  int8_t gear_feedback = speed_in->gear;
  static int8_t last_gear_cmd = 1;
  int8_t gear_cmd = 1;  // default D mode
  bool bemergency = false;

  if (gear_feedback == vehicle_gear_feedback::R)
    feedback_speed = feedback_speed * (-1.0);  // 倒档时速度反馈取反

  // 这段代码的含义是快到达目标点时期望速度要降下来
  if (!trajectory_.empty()) {
    // stop_index_是最后一个点
    double stop_index_speed =
        stop_index_ > nearest_index_ ?
        std::sqrt(2 * deceleration_ *(trajectory_[stop_index_]->path_point().s() - trajectory_[nearest_index_]->path_point().s())): .0;
    if (stop_index_ <= nearest_index_) bemergency = true;
    if (stop_index_speed < std::fabs(target_speed_))
      target_speed_ = target_speed_ > 0 ? stop_index_speed : -stop_index_speed;
  }

  //  积分消除静差
  if (std::fabs(target_speed_ - feedback_speed) < std::fabs(target_speed_)*0.5)
    integral_speed_ += (target_speed_ - feedback_speed);
  integral_speed_ = common::math::Clamp(integral_speed_, -integral_speed_max_,
                                        integral_speed_max_);

  double torque_cmd =
      kp_speed_ * (target_speed_ - feedback_speed) + ki_speed_ * integral_speed_;
  torque_cmd = common::math::Clamp(torque_cmd, -torque_max_, torque_max_);

  if (fabs(feedback_speed) < 0.1 && fabs(target_speed_) >= 0.1) {  //仅在速度小于一定阈值时切换档位，否则保持当前档位
    gear_cmd = target_speed_ > 0 ? vehicle_gear_cmd::D
                                 : vehicle_gear_cmd::R;
  } else
    gear_cmd = last_gear_cmd;

  last_gear_cmd = gear_cmd;

  if (bstop_) {
    SpeedPub(.0, stop_brake_cmd_, gear_cmd);
  } else if (bemergency || target_speed_ * feedback_speed < 0. ||
             ((std::fabs(feedback_speed) - std::fabs(target_speed_) > 1.0) &&
              std::fabs(feedback_speed) > 1.5 * std::fabs(target_speed_))) {
    integral_speed_ = 0.;
    SpeedPub(.0, emergency_brake_cmd_, gear_cmd);
    // printf("emergency brake!");
  } else if ((std::fabs(feedback_speed) - std::fabs(target_speed_) > .5) &&
             std::fabs(feedback_speed) > 1.3 * std::fabs(target_speed_)) {
    integral_speed_ = 0.;
    SpeedPub(.0, slow_brake_cmd_, gear_cmd);
    // printf("slow brake!");
  } else if (target_speed_ * torque_cmd < 0.) {
    SpeedPub(.0, brake_ratio_ * std::fabs(torque_cmd), gear_cmd);
  } else {
    SpeedPub(fabs(torque_cmd), .0, gear_cmd);
  }
}

void Control::SteerCallback(const cyber_msgs::SteerFeedbackConstPtr& steer_in) {
  if (!bparking_) return;
  double feedback_steer =
      steer_in->SteerAngle / (57.3 * 15.58);  // deg->rad, 是方向盘还是车身的?
  //std::cout << "feedback:" << steer_in->SteerAngle << std::endl;
  //注意: target_steer_目前是前车轮的，转为方向盘需*15.58
  // double steer_cmd = target_steer_ + kp_steer_ * (target_steer_ - feedback_steer);
  double steer_cmd = target_steer_;
  // double steer_cmd = steer_cmd < -steer_max_ ? -steer_max_ : steer_cmd;
  steer_cmd = common::math::Clamp(steer_cmd, -steer_max_ / (57.3 * 15.58),
                                  steer_max_ / (57.3 * 15.58));
  steer_cmd = steer_cmd * 57.3 * 15.58;  // rad->deg->方向盘转角
  //std::cout << "steer:" << steer_cmd << std::endl;
  SteerPub(steer_cmd);
}



void Control::TrajectoryCallback(const nav_msgs::PathConstPtr& trajectory_in) {
  NewTrajReset();
  // Reset();
  if (trajectory_in->poses.empty() || (trajectory_in->poses.size() == 1) || (trajectory_in->poses.size() == 2)) {
    AWARN << "trajectory is empty, 1 or 2!";
    return;
  }

  double total_length = 0;
  for (int index = 0; index < trajectory_in->poses.size(); index++) {
    std::unique_ptr<common::TrajectoryPoint> trajectory_point =
        std::make_unique<common::TrajectoryPoint>();
    common::PathPoint* path_point = trajectory_point->mutable_path_point();

    path_point->set_x(trajectory_in->poses[index].pose.position.x);
    path_point->set_y(trajectory_in->poses[index].pose.position.y);
    path_point->set_z(trajectory_in->poses[index].pose.position.z);
    path_point->set_theta(tf::getYaw(trajectory_in->poses[index].pose.orientation)); // 轨迹点的偏航角


    if (index > 0) {
      double tmp_x = trajectory_in->poses[index].pose.position.x - trajectory_in->poses[index - 1].pose.position.x;
      double tmp_y = trajectory_in->poses[index].pose.position.y - trajectory_in->poses[index - 1].pose.position.y;
      total_length += std::sqrt(tmp_x * tmp_x + tmp_y * tmp_y);

    }
    path_point->set_s(total_length); // accumulated distance from beginning of the path

    // int last = index - 1;
    // int current = index;
    // int next = index + 1;
    // if (index == 0){
    //   last = index;
    //   current = index + 1;
    //   next = index + 2;
    // } else if (index == trajectory_in->poses.size() - 1) {
    //   last = index - 2;
    //   current = index - 1;
    //   next = index;
    // }
    // double kappa = estimateKappa(trajectory_in->poses[last], trajectory_in->poses[current], trajectory_in->poses[next]);
    // path_point->set_kappa(kappa);

  
    double kappa = 0;
    // fix: kappa计算有问题
    int next_index = index + 1;
    int current_index = index;
    if (index == trajectory_in->poses.size() - 1) {
      next_index = index;
      current_index = index - 1;
    }

    // calculate kappa
    double delta_s;
    double tmp_x = trajectory_in->poses[next_index].pose.position.x - trajectory_in->poses[current_index].pose.position.x;
    double tmp_y = trajectory_in->poses[next_index].pose.position.y - trajectory_in->poses[current_index].pose.position.y;
    delta_s = std::sqrt(tmp_x * tmp_x + tmp_y * tmp_y);
    kappa = abs((tf::getYaw(trajectory_in->poses[next_index].pose.orientation) - tf::getYaw(trajectory_in->poses[current_index].pose.orientation)) / (delta_s + 0.000001));

    if (kappa > 1.0) {
      kappa = 0.0;
    }
    // fix: 没有设置kappa
    path_point->set_kappa(kappa);

    // ROS_INFO("Expect speed: %f m/s", expect_speed_);




    // fix: add direction adjustment
    int speed_direction = 0; // 1是前进档，-1是倒档

    int curr_index = index;
    next_index = index + 1;
    if (index == trajectory_in->poses.size() - 1) {
      curr_index = index - 1;
      next_index = index;
    }
    double delta_x = trajectory_in->poses[next_index].pose.position.x - trajectory_in->poses[curr_index].pose.position.x;
    double delta_y = trajectory_in->poses[next_index].pose.position.y - trajectory_in->poses[curr_index].pose.position.y;

    double traj_heading = std::atan2(delta_y, delta_x);
    double vehicle_heading = path_point->theta();

    double heading_diff = traj_heading - vehicle_heading;

    // 将角度差归一化到 [-π, π] 区间
    while (heading_diff > M_PI) heading_diff -= 2 * M_PI;
    while (heading_diff < -M_PI) heading_diff += 2 * M_PI;

    if (std::cos(heading_diff) > 0) {
        speed_direction = 1; // 前进档
    } else {
        speed_direction = -1; // 倒档
    }



    trajectory_point->set_v(speed_direction * std::abs(expect_speed_));


    ROS_INFO("New trajectory(x, y, z, yaw, kappa, total_length): [%f, %f, %f, %f, %f, %f]",
            trajectory_in->poses[index].pose.position.x,
            trajectory_in->poses[index].pose.position.y,
            trajectory_in->poses[index].pose.position.z,
            tf::getYaw(trajectory_in->poses[index].pose.orientation) * 57.3f,
            kappa,
            total_length);

    trajectory_.push_back(std::move(trajectory_point));
  }


  stop_index_ = trajectory_in->poses.size() - 1;

  AINFO << "Updated path size: " << trajectory_.size();
  bstop_ = false;
}

void Control::VehiclePoseCallback(const nav_msgs::OdometryConstPtr& odom_in) {
  if (bstop_) return;

  // 初始化位姿 新轨迹到来后自动复位
  if (!pose_initial_flag_) {
    tf2::fromMsg(odom_in->pose.pose, tf2_base_pose_);
    pose_initial_flag_ = true;
  }

  tf2::Transform tf2_pose;
  tf2::fromMsg(odom_in->pose.pose, tf2_pose);
  tf2::Transform relative_tf = tf2_base_pose_.inverseTimes(tf2_pose);

  // 将tf2::Transform转换回PoseStamped
  geometry_msgs::PoseStamped relative_pose;
  relative_pose.header = odom_in->header; // 使用相同的头信息
  geometry_msgs::Transform relative_transform = tf2::toMsg(relative_tf);
  relative_pose.pose.orientation = relative_transform.rotation;
  relative_pose.pose.position.x = relative_transform.translation.x;
  relative_pose.pose.position.y = relative_transform.translation.y;
  relative_pose.pose.position.z = relative_transform.translation.z;

  // 计算roll, pitch, yaw
  tf2::Quaternion q(relative_pose.pose.orientation.x, relative_pose.pose.orientation.y,
                    relative_pose.pose.orientation.z, relative_pose.pose.orientation.w);
  tf2::Matrix3x3 m(q);
  double roll, pitch, yaw;
  m.getRPY(roll, pitch, yaw);
  // 创建车辆当前位姿对象
  common::math::Pose2d vehicle_pose(relative_pose.pose.position.x,
                                    relative_pose.pose.position.y,
                                    tf::getYaw(relative_pose.pose.orientation));

  // 检查最近点是否超出轨迹大小
  if (nearest_index_ >= trajectory_.size()) {
    AERROR << "Nearest point is more than trajectory size!";
    return;
  }
  // 计算到最近点的距离
  double nearest_distance = std::hypot(
      vehicle_pose.x() - trajectory_[nearest_index_]->path_point().x(),
      vehicle_pose.y() - trajectory_[nearest_index_]->path_point().y());
  // 查找更近的点
  if (nearest_index_ < trajectory_.size() - 1) {
    for (int i = nearest_index_ + 1; i < trajectory_.size(); ++i) {
      double next_distance =
          std::hypot(vehicle_pose.x() - trajectory_[i]->path_point().x(),
                     vehicle_pose.y() - trajectory_[i]->path_point().y());
      if (next_distance < 2.0) {
        if (next_distance < nearest_distance) {
          nearest_index_ = i;
          nearest_distance = next_distance;
        } else {
          break;
        }
      }
    }
  } else {
    AWARN << "Control final, but warn.";
  }
  // 报警距离过大的情况
  if (nearest_distance > 2.0) {
    AERROR_EVERY(50) << "The nearest trajectory point is more than 2m";
  }

  // 发布最近点索引
  std_msgs::UInt64 nearest_index_msg;
  nearest_index_msg.data = nearest_index_;
  // 如果接近终点，请求新的路径或重置系统
  if (nearest_index_ > trajectory_.size() - 2) { // fix: reserved point 5 change to 2; remove srv start
    NewTrajReset();
    AINFO << "Complete control!";
    // ros::ServiceClient client = nh_->serviceClient<std_srvs::SetBool>("/e2e_parking/srv_start");
    // std_srvs::SetBool srv;
    // srv.request.data = true;
    // client.call(srv);
    return;
  }

  int control_index = nearest_index_;


  // // fix: 去掉预瞄
  // for (; control_index < trajectory_.size(); ++control_index) {
  //   if (trajectory_[control_index]->path_point().s() -
  //           trajectory_[nearest_index_]->path_point().s() >=
  //       rear_lookahead_distance_) {
  //     break;
  //   }
  // }
  // control_index = (control_index > (trajectory_.size() - 1)) ? (trajectory_.size() - 1): control_index;


  target_speed_ = trajectory_[nearest_index_]->v();

  common::math::Pose2d nearest_pose(
      trajectory_[control_index]->path_point().x(),
      trajectory_[control_index]->path_point().y(),
      trajectory_[control_index]->path_point().theta());

  // 计算误差 从车辆位置指向最近路径点的向量在垂直于路径方向上的分量长度，反映了车辆相对于路径的横向偏移量
  double distance_error = common::math::CrossProd(
      nearest_pose.x() - vehicle_pose.x(), nearest_pose.y() - vehicle_pose.y(),
      cos(nearest_pose.theta()), sin(nearest_pose.theta()));

  double angle_error =
      common::math::AngleDiff(nearest_pose.theta(), vehicle_pose.theta());
  std::cout<<"distance_error:"<<distance_error<<std::endl;
  std::cout<<"angle_error:"<<angle_error<<std::endl;

  // 计算目标转向角
  double target_steer = rear_feedback_.ComputeSteer(
      distance_error, angle_error,
      trajectory_[control_index]->path_point().kappa(), target_speed_);

  target_steer_ = common::math::NormalizeAngle(target_steer); // 将角度调整到[-pi, pi]之间
  former_steer_ = target_steer_;
}


void Control::configCallback(parking::control_paramConfig& config,
                             uint32_t level) {
  if (config.update_param) {
    kp_steer_ = config.kp_steer;
    kp_speed_ = config.kp_speed;
    ki_speed_ = config.ki_speed;
    filter_param_ = config.filter_param;
    steer_max_ = config.steer_max;
    integral_speed_max_ = config.integral_speed_max;
    stop_brake_cmd_ = config.stop_brake_cmd;
    slow_brake_cmd_ = config.slow_brake_cmd;
    emergency_brake_cmd_ = config.emergency_brake_cmd;
    brake_ratio_ = config.brake_ratio;
    deceleration_ = config.deceleration;
    rear_lookahead_distance_ = config.rear_lookahead_distance;
    rear_feedback_.SetKpDistance(config.kp_distance);
    rear_feedback_.SetKdDistance(config.kd_distance);
    rear_feedback_.SetKpAngle(config.kp_angle);
    rear_feedback_.SetKdAngle(config.kd_angle);
    pure_pursuit_.SetLookaheadDis(config.lookahead_distance);
    pure_pursuit_.SetKdpp(config.kp_dd);

    config.update_param = false;
    printf(
        "Control param update!\n"
        "kp_steer: %g\n"
        "kp_speed: %g\n"
        "ki_speed: %g\n"
        "filter_param: %g\n"
        "steer_max: %g\n"
        "integral_speed_max: %g\n"
        "stop_brake_cmd: %g\n"
        "slow_brake_cmd: %g\n"
        "emergency_brake_cmd: %g\n"
        "brake_ratio: %g\n"
        "deceleration: %g\n"
        "kp_distance: %g\n"
        "kd_distance: %g\n"
        "kp_angle: %g\n"
        "kd_angle: %g\n"
        "rear_lookahead_distance: %g\n"
        "%s/--\t--\t--/\n",
        kp_steer_, kp_speed_, ki_speed_, filter_param_, steer_max_,
        integral_speed_max_, stop_brake_cmd_, slow_brake_cmd_,
        emergency_brake_cmd_, brake_ratio_, deceleration_, config.kp_distance,
        config.kd_distance, config.kp_angle, config.kd_angle,
        rear_lookahead_distance_, WHITE);
  }
}

}  // namespace control
}  // namespace cyberc3

int main(int argc, char** argv) {
  ros::init(argc, argv, "parking_control");

  google::InitGoogleLogging("parking_control");

  FLAGS_stderrthreshold = google::INFO;
  FLAGS_colorlogtostderr = true;
  FLAGS_log_prefix = true;
  FLAGS_logbufsecs = 0;
  FLAGS_max_log_size = 1024;
  FLAGS_log_dir = expand_catkin_ws("/log/");
  // static_cast<std::string>(getenv("HOME")) + "/Projects/IVFC2021/log/";

  ros::NodeHandle nh("~");
  cyberc3::control::Control parking_control(&nh);

  ros::spin();
  return 0;
}
