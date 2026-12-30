//
// 2021.05.07 zhu-hu
//
#pragma once

#include <dynamic_reconfigure/server.h>
#include <lqr_controller/lqr_controllerConfig.h>
#include <stdio.h>

#include <Eigen/Core>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

#include "common/log.h"
#include "common/math/linear_quadratic_regulator.h"
#include "common/math/math_utils.h"
#include "cyber_msgs/LocalTrajList.h"
#include "cyber_msgs/LocalizationEstimate.h"
#include "cyber_msgs/SteerFeedback.h"
#include "cyber_msgs/steercmd.h"
#include "geometry_msgs/PoseStamped.h"
#include "ros/ros.h"
#include "std_msgs/Float64.h"
#include "std_msgs/Int32MultiArray.h"
#include "std_msgs/Int8.h"
#include "tf/transform_datatypes.h"

namespace controller {
namespace lqr_controller {

using namespace std;
using Matrix = Eigen::MatrixXd;

class LqrController {
 public:
  LqrController();
  ~LqrController();

 private:
  struct TrajPoint {
    geometry_msgs::Pose point;
    double heading;
    int mode;
    TrajPoint(geometry_msgs::Pose point_in, int mode_in)
        : point(point_in), mode(mode_in) {}
  };
  struct Tmp_param {
    vector<TrajPoint> tmp_target_trajectory;
    int tmp_current_point;
    int tmp_change_lane_point;
    double tmp_mean_kappa;
    // Tmp_param(vector <TrajPoint> tmp_target_trajectory_in,int
    // current_point_in = 0,int change_lane_point_in = 0):
    // tmp_target_trajectory(tmp_target_trajectory_in),current_point(current_point_in),change_lane_point(change_lane_point_in){}
  };
  ros::NodeHandle pnh_;
  ros::Subscriber sub_localization_;
  ros::Subscriber sub_localtraj_;
  ros::Subscriber sub_steerfeedback_;
  ros::Subscriber sub_stager_mode_;
  ros::Publisher pub_steer_cmd_;

  cyber_msgs::LocalTrajList target_traj_;
  cyber_msgs::LocalizationEstimate localization_;

  geometry_msgs::PoseStamped current_pose_;
  double current_yaw_;
  double current_vel_;
  double current_ang_;

  //当前的前轮转角，来源于can的steerfeedback,需要经过一个方向盘转角到前轮转角的映射函数
  double current_steer_;
  double current_wheel_degree_;
  double current_wheel_rad_;
  int localization_status_;
  geometry_msgs::PoseStamped reference_pose_;
  geometry_msgs::PoseStamped target_pose_;
  double target_pose_yaw_;
  vector<TrajPoint> target_trajectory_;
  Tmp_param global_param_;  //全局参数变量，用来保护，代替进程锁

  bool path_flag = false;
  bool target_flag = false;
  bool bparking_ = false;
  int stager_mode_;
  int change_lane_point = -1;
  int current_point = 0;  //车辆（后轮）当前位置点

  double filter_param_;
  double wheelbase_;
  double k_wheel2steering_;

  double max_delta_steering_degree_;
  double max_steering_degree_;
  double uturn_max_steering_degree_;
  double max_wheel_degree_;

  const double ts_ = 0.05;  // 20Hz
  const double lqr_eps_ = 0.00001;
  const double lqr_max_iter_ = 150;

  double final_steering_degree_;
  double former_steering_degree_;

  const int state_size_ = 3;
  const int control_size_ = 2;

  Eigen::MatrixXd matrix_state_;
  // state matrix
  Eigen::MatrixXd matrix_a_;
  // discrete state matrix
  Eigen::MatrixXd matrix_ad_;
  // control matrix
  Eigen::MatrixXd matrix_b_;
  // discrete control matrix
  Eigen::MatrixXd matrix_bd_;
  // state authority matrix
  Eigen::MatrixXd matrix_q_;
  // control authority matrix
  Eigen::MatrixXd matrix_r_;
  // output matrix K
  Eigen::MatrixXd matrix_k_;

  cyber_msgs::steercmd steer_cmd_;

  dynamic_reconfigure::Server<::lqr_controller::lqr_controllerConfig> dr_srv;

  dynamic_reconfigure::Server<
      ::lqr_controller::lqr_controllerConfig>::CallbackType cb;

  void configCallback(::lqr_controller::lqr_controllerConfig &config,
                      uint32_t level);

  void update_matrix();

  // update target point
  void update_target_point();

  void TrajectoryCallback(const cyber_msgs::LocalTrajList::ConstPtr &traj_ptr);
  void LocalizationCallback(
      const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in);
  void SteerCallback(const cyber_msgs::SteerFeedback::ConstPtr &msg);
  void stagerModeCallback(const std_msgs::Int8 mode_in);

  //方向盘到前轮转角转换函数(单位是 度 到 度)
  double Steering2Wheel(double steering_angle);

  //前轮转角到方向盘打角转换函数(单位是 度 到 度)
  double Wheel2Steering(double wheel_angle);
};

}  // namespace lqr_controller
}  // namespace controller
