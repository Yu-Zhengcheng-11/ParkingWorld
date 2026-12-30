/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file vehicle_param.h
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-11-03
 *
 * @maintainer
 */
#pragma once

namespace vehicle_param {
constexpr double kWidth = 1.86;
constexpr double kLength = 4.515;
constexpr double kRearToBack = 0.96;
constexpr double kTurningRadius =
    4.3;  //方向盘打死之后的转弯半径是4.3米，之前是6
constexpr double kWheelBase = 2.65; // 车辆轴距，前后轮中心距离
}  // namespace vehicle_param

namespace vehicle_gear_feedback {
constexpr signed char R = 9;
constexpr signed char D = 11;
constexpr signed char P = 10;
constexpr signed char N = 0;
}  // namespace vehicle_gear_feedback

namespace vehicle_gear_cmd {
constexpr signed char D = 1;
constexpr signed char R = 2;
}  // namespace vehicle_gear_cmd
