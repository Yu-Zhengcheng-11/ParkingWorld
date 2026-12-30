/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file pure_pursuit.cpp
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-10-21
 *
 * @maintainer
 */

#include "parking/control/controller/pure_pursuit.h"

#include <limits>

#include "common/params/vehicle_param.h"

namespace cyberc3 {
namespace control {

double PurePursuit::ComputeSteer(
    int nearest_index, const common::math::Pose2d &vehicle_pose,
    const std::vector<std::unique_ptr<common::TrajectoryPoint>> &trajectory) {
  double lookahead_x = trajectory[nearest_index]->path_point().x();
  double lookahead_y = trajectory[nearest_index]->path_point().y();
  for (int i = nearest_index; i < trajectory.size(); i++) {
    if (std::hypot(trajectory[i]->path_point().x() - vehicle_pose.x(),
                   trajectory[i]->path_point().y() - vehicle_pose.y()) >
        lookahead_distance_) {
      lookahead_x = trajectory[i]->path_point().x();
      lookahead_y = trajectory[i]->path_point().y();
      break;
    }
  }
  double theta = trajectory.back()->path_point().theta();
  while (std::hypot(lookahead_x - vehicle_pose.x(),
                    lookahead_y - vehicle_pose.y()) < lookahead_distance_) {
    lookahead_x += 0.1 * std::cos(theta);
    lookahead_y += 0.1 * std::sin(theta);
  }

  common::math::Vec2d goal(lookahead_x - vehicle_pose.x(),
                           lookahead_y - vehicle_pose.y());

  double cmd =
      std::atan(2 * vehicle_param::kWheelBase *
                std::sin(goal.Angle() - vehicle_pose.theta()) / goal.Length());

  double steer = cmd + kd_pp_ * (cmd - last_cmd_);
  last_cmd_ = cmd;

  return steer;
}
void PurePursuit::SetLookaheadDis(const double &lookahead_distance) {
  lookahead_distance_ = lookahead_distance;
}
void PurePursuit::SetKdpp(const double &kd_pp) { kd_pp_ = kd_pp; }

}  // namespace control
}  // namespace cyberc3
