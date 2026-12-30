/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file parking_lot.h
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-09-27
 *
 * @maintainer
 */

#pragma once

#include <set>

#include <opencv2/core/mat.hpp>

#include "common/math/pose2d.h"

namespace cyberc3 {
namespace planning {
struct Lot {
  common::math::Pose2d lot_pose;
  std::size_t nid;
  std::set<std::pair<int, int>> occupy_index;
  unsigned char occupy_count = 0;
  Lot(double x, double y, double theta, std::size_t id,
      std::set<std::pair<int, int>>& refer_occupy_index)
      : lot_pose(x, y, theta), nid(id) {
    occupy_index = refer_occupy_index;
    if (occupy_index.empty()) printf("Lots map error!\n");
  }
};
}  // namespace planning
}  // namespace cyberc3
