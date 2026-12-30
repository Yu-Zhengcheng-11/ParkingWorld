/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file rear_feedback.h
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-11-03
 *
 * @maintainer
 */

#pragma once

#include <ros/ros.h>

#include "common/log.h"

namespace cyberc3 {
namespace control {

class RearFeedback {
 public:
  explicit RearFeedback(const ros::NodeHandle& nh)
      : last_angle_error_(0.0), last_distance_error_(0.0) {
    nh.param<double>("kp_distance", kp_distance_, 0.5);
    nh.param<double>("kd_distance", kd_distance_, 0.0);
    nh.param<double>("kp_angle", kp_angle_, 1.4);
    nh.param<double>("kd_angle", kd_angle_, 0.0);
    printf("%sController rear_feedback init done!\n", CYAN);
    printf(
        "kp_distance: %g\n"
        "kd_distance: %g\n"
        "kp_angle: %g\n"
        "kd_angle: %g\n"
        "%s/--\t--\t--/\n",
        kp_distance_, kd_distance_, kp_angle_, kd_angle_, WHITE);
  }
  virtual ~RearFeedback() = default;

  double ComputeSteer(double distance_error, double angle_error, double kappa,
                      double target_speed);
  void SetKpDistance(const double& kp_distance);
  void SetKdDistance(const double& kd_distance);
  void SetKpAngle(const double& kp_angle);
  void SetKdAngle(const double& kd_angle);

 private:
  double last_distance_error_;
  double last_angle_error_;

  double kp_distance_;
  double kd_distance_;
  double kp_angle_;
  double kd_angle_;
};
}  // namespace control
}  // namespace cyberc3
