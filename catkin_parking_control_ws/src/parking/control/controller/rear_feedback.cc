/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file rear_feedback.cc
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-11-03
 *
 * @maintainer
 */

#include "parking/control/controller/rear_feedback.h"

#include <limits>

#include "common/params/vehicle_param.h"

namespace cyberc3 {
namespace control {
double RearFeedback::ComputeSteer(double distance_error, double angle_error,
                                  double kappa, double target_speed) {
  // double sum_distance_error =
  //     kp_distance_ * distance_error +
  //     kd_distance_ * (distance_error - last_distance_error_);
  // double sum_angle_error =
  //     kp_angle_ * angle_error + kd_angle_ * (angle_error - last_angle_error_);

  double sum_distance_error = distance_error;
  double sum_angle_error = angle_error;

  last_distance_error_ = distance_error;
  last_angle_error_ = angle_error;

  double sin_angle;
  if (std::fabs(angle_error) < std::numeric_limits<double>::epsilon())
    sin_angle = 1;
  else
    sin_angle = sin(angle_error) / angle_error;
  int sign_speed = (target_speed > 0.0) - (target_speed < 0.0);

  return std::atan(
      vehicle_param::kWheelBase *
      (kappa * std::cos(angle_error) / (1 - kappa * distance_error) -
       sign_speed * sum_angle_error - sum_distance_error * sin_angle));
}
void RearFeedback::SetKpDistance(const double& kp_distance) {
  kp_distance_ = kp_distance;
}
void RearFeedback::SetKdDistance(const double& kd_distance) {
  kd_distance_ = kd_distance;
}
void RearFeedback::SetKpAngle(const double& kp_angle) { kp_angle_ = kp_angle; }
void RearFeedback::SetKdAngle(const double& kd_angle) { kd_angle_ = kd_angle; }

}  // namespace control
}  // namespace cyberc3
