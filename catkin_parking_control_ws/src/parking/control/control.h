/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file controller.h
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-10-11
 *
 * @maintainer
 */

#pragma once

#include <memory>
#include <vector>

#include "parking/control_paramConfig.h"
#include <dynamic_reconfigure/server.h>
#include <ros/ros.h>

#include "cyber_msgs/LocalizationEstimate.h"
#include "cyber_msgs/ParkingTrajList.h"
#include "cyber_msgs/SpeedFeedback.h"
#include "cyber_msgs/SteerFeedback.h"
#include "cyber_msgs/brakecmd.h"
#include "cyber_msgs/speedcmd.h"
#include "cyber_msgs/steercmd.h"
#include <std_msgs/Bool.h>
#include <std_msgs/Int8.h>
#include <std_msgs/UInt64.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "common/math/math_utils.h"
#include "common/struct/pnc_point.h"
#include "common/utils/find_path.h"
#include "parking/control/controller/pure_pursuit.h"
#include "parking/control/controller/rear_feedback.h"
#include "parking/control/controller/parking_lqr.h"
namespace cyberc3 {
namespace control {

// copy from src/control/speed_controller_test.h
const double TORQUE_MAX = 3000.0;  //底层最大可到5000
const double TORQUE_MIN = 0.0;
const double SPEED_MAX = 36;  // 36km/h
const double SPEED_MIN = 0;
const double BRAKE_MAX = 0.0;
const double BRAKE_MIN = -4.0;
const double BRAKE_MAX_GAP =
    -0.05;  // 两帧之间最大刹车增加直用于平滑刹车，绝对值越小越平滑，也越危

class Control {
 public:
  explicit Control(ros::NodeHandle *nh);
  virtual ~Control() = default;

  void Reset();
  void NewTrajReset();
  void SpeedPub(const double torque_in, const double brake_in, const int gear);
  void SteerPub(const double steer_in);

 private:
  ros::NodeHandle *nh_;

  ros::Publisher pub_steer_cmd_;
  ros::Publisher pub_speed_cmd_;
  ros::Publisher pub_brake_cmd_;
  ros::Publisher pub_nearest_index_;
  ros::Publisher pub_rviz_trajectory_;
  ros::Publisher pub_rqt_current_kappa_;
  ros::Publisher pub_rqt_angle_error_;
  ros::Publisher pub_rqt_distance_error_;
  ros::Publisher pub_rqt_speedfeedback_;
  ros::Publisher pub_rqt_steerfeedback_;
  ros::Publisher pub_rqt_steercmd_;
  ros::Publisher pub_rqt_gearcmd_;
  ros::Publisher pub_rqt_speedcmd_;
  ros::Publisher pub_rqt_steertarget_;
  ros::Publisher pub_rqt_speedtarget_;

  ros::Subscriber sub_trajectory_;
  ros::Subscriber sub_vehicle_pose_;
  ros::Subscriber sub_speed_;
  ros::Subscriber sub_steer_;
  ros::Subscriber sub_start_;
  ros::Subscriber sub_finished_;
  ros::Subscriber sub_stop_index_;

  dynamic_reconfigure::Server<parking::control_paramConfig> dr_srv;
  dynamic_reconfigure::Server<parking::control_paramConfig>::CallbackType dr_cb;

  std::vector<std::unique_ptr<common::TrajectoryPoint>> trajectory_;

//   std::vector<std::unique_ptr<nav_msgs::Path>> trajectory_;

  bool pose_initial_flag_;
  tf2::Transform tf2_base_pose_;

  bool bparking_;
  bool bstop_;
  bool brear_;
  std::size_t stop_index_;
  std::size_t nearest_index_;
  double target_steer_;
  double target_speed_;
  double integral_speed_;
  double former_steer_;

  PurePursuit pure_pursuit_;
  RearFeedback rear_feedback_;
  LinearQuadratic linear_quadratic_;
  double steer_zero_;
  double steer_max_;
  double speed_max_;
  double integral_speed_max_;
  double torque_max_;
  double torque_min_;
  double brake_max_;
  double brake_min_;
  double kp_steer_;
  double kp_speed_;
  double ki_speed_;
  double filter_param_;
  double stop_brake_cmd_;
  double slow_brake_cmd_;
  double emergency_brake_cmd_;
  double brake_ratio_;
  double deceleration_;
  double rear_lookahead_distance_;  // lookahead distance for rear feedback
  double expect_speed_;

//   void TrajectoryCallback(
//       const cyber_msgs::ParkingTrajListConstPtr &trajectory_in);
  void TrajectoryCallback(const nav_msgs::PathConstPtr &trajectory_in);
  void SpeedCallback(const cyber_msgs::SpeedFeedbackConstPtr &speed_in);
  void SteerCallback(const cyber_msgs::SteerFeedbackConstPtr &steer_in);
  // void VehiclePoseCallback(
  //     const cyber_msgs::LocalizationEstimateConstPtr &pose_in);
  void VehiclePoseCallback(const nav_msgs::OdometryConstPtr& odom_in);
  void StartCallback(const std_msgs::BoolConstPtr &start_in);
  void FinishedCallback(const std_msgs::BoolConstPtr &finished_in);
  void StopIndexCallback(const std_msgs::UInt64ConstPtr &stop_index_in);
  void configCallback(parking::control_paramConfig &config, uint32_t level);
};
}  // namespace control
}  // namespace cyberc3
