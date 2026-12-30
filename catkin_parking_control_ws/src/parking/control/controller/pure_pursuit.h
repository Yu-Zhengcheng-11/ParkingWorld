/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file pure_pursuit.h
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-10-11
 *
 * @maintainer
 */

#pragma once

#include <ros/ros.h>

#include <memory>
#include <vector>

#include "common/log.h"
#include "common/math/pose2d.h"
#include "common/struct/pnc_point.h"

namespace cyberc3 {
namespace control {

class PurePursuit {
 public:
  explicit PurePursuit(const ros::NodeHandle &nh) : last_cmd_(0.0) {
    nh.param<double>("lookahead_distance", lookahead_distance_, 2.0);
    nh.param<double>("kd_pp", kd_pp_, 0.0);
    printf("%sController pure_pursuit init done!\n", BLUE);
    printf(
        "lookahead_distance: %g\n"
        "kd_pp: %g\n"
        "%s/--\t--\t--/\n",
        lookahead_distance_, kd_pp_, WHITE);
  }
  virtual ~PurePursuit() = default;

  double ComputeSteer(
      int nearest_index, const common::math::Pose2d &vehicle_pose,
      const std::vector<std::unique_ptr<common::TrajectoryPoint>> &trajectory);
  void SetLookaheadDis(const double &lookahead_distance);
  void SetKdpp(const double &kd_pp);

 private:
  double last_cmd_;

  double lookahead_distance_;
  double kd_pp_;
};
}  // namespace control
}  // namespace cyberc3
