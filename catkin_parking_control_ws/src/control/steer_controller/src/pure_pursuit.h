#ifndef _PURE_PURSUIT_H
#define _PURE_PURSUIT_H

#include <stdio.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

#include "common/log.h"
#include "cyber_msgs/LocalTrajList.h"
#include "cyber_msgs/LocalTrajPoint.h"
#include "cyber_msgs/LocalizationEstimate.h"
#include "cyber_msgs/steercmd.h"
#include "geometry_msgs/Pose.h"
#include "geometry_msgs/PoseArray.h"
#include "geometry_msgs/PoseStamped.h"
#include "ros/ros.h"
#include "std_msgs/Bool.h"
#include "std_msgs/Float64.h"
#include "std_msgs/Int8.h"
#include "tf/transform_datatypes.h"
#include "visualization_msgs/Marker.h"
#include "visualization_msgs/MarkerArray.h"

// Dynamic reconfigure includes.
#include <dynamic_reconfigure/server.h>
// Auto-generated from cfg/ directory.
#include "steer_controller/pursuit_paramConfig.h"

using namespace std;

#define STEER_ERROR_QUEUE_SIZE 50

// #define WHEELBASE 2.5
// #define WHEEL_MAX 3800 //0.1 度
// #define WHEEL_ZERO 200 //方向盘零位，向左为负，单位0.1 度
// #define UTURN_WHEEL_MAX 4300
class PurePursuit {
 public:
  PurePursuit();
  ~PurePursuit();

 private:
  struct TrajPoint {
    geometry_msgs::Pose point;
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
  //---------定义成员变量----------------
  bool path_flag;
  bool target_flag;
  bool bparking_;

  int change_lane_point;
  double reference_distance_last;
  double wheel_output_last;
  int current_point;  //车辆（后轮）当前位置点
  double current_steer_angle;
  double temp_steer_error;
  double inter_steer_error;
  double former_steer_cmd;
  double former_reference_distance;
  double temp_steer_cmd;
  double final_steer_cmd;
  cyber_msgs::steercmd wheel_output;
  queue<double> steer_error_queue;

  // cyber_msgs::steercmd steer_cmd_;

  double Min_ref_speed;
  double K_ref_0_20;
  double K_ref_20_40;
  double K_ref_40_60;
  double Kp_error;
  double Ki_error;
  double filter_param;
  double Kp_wheel;

  double wheelbase;
  double wheel_max;   // 0.1 度
  double wheel_zero;  //方向盘零位，向左为负，单位0.1 度
  double uturn_wheel_max;

  double straight_preview_dis_ = 0.0;
  double turnright_preview_dis_ = 0.0;
  double turnleft_preview_dis_ = 0.0;
  double uturn_preview_dis_ = 0.0;
  double parking_preview_dis_ = 0.0;
  double launch_preview_dis_ = 0.0;
  double default_preview_dis_ = 0.0;
  double rrt_preview_dis_ = 0.0;

  double current_yaw;
  double current_ang;
  double current_vel;
  double stanley_cmd;
  int localization_status;
  int stager_mode_;
  double stager_distance_;
  geometry_msgs::PoseStamped current_pose;
  geometry_msgs::PoseStamped reference_pose;
  geometry_msgs::PoseStamped target_pose;
  geometry_msgs::PoseArray target_path;
  vector<TrajPoint> target_trajectory;
  Tmp_param global_param;  //全局参数变量，用来保护，代替进程锁

  double desire_reference_distance_idling_ = 6;  //怠速行驶的正常速度,单位:m/s
  double desire_reference_distance_intersection_ = 8;  //路口时候的速度,单位:m/s
  double desire_reference_distance_change_lane_ = 13;  //换道时候的速度,单位:m/s
  double desire_reference_distance_lane_ =
      35;  //在直道上行驶的正常速度,单位:m/s

  double mean_kappa_lane_up_ = 0.003;           //直道kappa区间上限
  double mean_kappa_change_lane_down_ = 0.01;   //换道kappa区间下限
  double mean_kappa_change_lane_up_ = 0.02;     //换道kappa区间上限
  double mean_kappa_intersection_down_ = 0.07;  //路口kappa区间下限
  double mean_kappa_intersection_up_ = 0.09;    //路口kappa区间上限
  double mean_kappa_idling_down_ = 0.2;         //怠速kappa区间下限

  //--------定义订阅者和发布者-----------
  ros::NodeHandle nh;
  ros::Publisher pub_steer_cmd;
  ros::Publisher pub_reference_pose;
  ros::Publisher pub_target_pose;
  ros::Publisher pub_target_path;
  ros::Publisher pub_control_target_point_;

  ros::Subscriber sub_target_path;
  ros::Subscriber sub_local_trajectory;
  ros::Subscriber sub_target;
  ros::Subscriber sub_stanley_cmd;
  ros::Subscriber sub_pose;
  ros::Subscriber sub_stager_mode;
  ros::Subscriber sub_parking_start_;
  ros::Subscriber sub_parking_finished_;

  //---------参数服务相关变量------------
  dynamic_reconfigure::Server<steer_controller::pursuit_paramConfig> dr_srv;
  dynamic_reconfigure::Server<
      steer_controller::pursuit_paramConfig>::CallbackType cb;

  //---------定义成员函数----------------
  void localTrajectoryCallback(
      const cyber_msgs::LocalTrajList::ConstPtr& path_in);
  void stagerModeCallback(const std_msgs::Int8 mode_in);
  void targetCallback(const std_msgs::Float64 target_in);
  void poseCallback(const cyber_msgs::LocalizationEstimate::ConstPtr& pose_in);
  void stanleyCallback(const std_msgs::Float64::ConstPtr& stanley_in);
  void configCallback(steer_controller::pursuit_paramConfig& config,
                      uint32_t level);
  void ShowTargetPoint(const geometry_msgs::PoseStamped in_target_point);

  void StartCallback(const std_msgs::Int8ConstPtr& start_in);
  void FinishedCallback(const std_msgs::BoolConstPtr& finished_in);
};

#endif
