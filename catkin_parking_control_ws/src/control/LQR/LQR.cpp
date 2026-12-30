#include "LQR.h"

#include "common/math/linear_interpolation.h"
#include "common/math/math_utils.h"

#include "common/params/vehicle_param.h"
namespace controller {
namespace LQR {
LQR::LQR() : pnh_("~") {
  matrix_state_ = Matrix::Zero(state_size_, 1);
  matrix_a_ = Matrix::Zero(state_size_, state_size_);
  matrix_ad_ = Matrix::Zero(state_size_, state_size_);
  matrix_a_coeff_ = Matrix::Zero(state_size_, state_size_);
  matrix_b_ = Matrix::Zero(state_size_, 1);
  matrix_bd_ = Matrix::Zero(state_size_, 1);
  matrix_q_ = Matrix::Zero(state_size_, state_size_);
  matrix_reverse_q_ = Matrix::Zero(state_size_, state_size_);
  matrix_r_ = Matrix::Identity(1, 1);
  matrix_k_ = Matrix::Zero(1, state_size_);

  enable_leadlag_control_ = false;
  enable_lookahead_back_control_ = false;

  cb = boost::bind(&LQR::configCallback, this, _1, _2);
  dr_srv.setCallback(cb);

  load_params();
  matrix_init();

  std::vector<double> den(3, 0.0);
  std::vector<double> num(3, 0.0);
  cyberc3::common::math::LpfCoefficients(model_configs_.ts, 10, &den, &num);

  digital_filter_.set_coefficients(den, num);

  leadlag_controller_.Init(leadlag_config_, model_configs_.ts);

  sub_localization_ = pnh_.subscribe("/localization/estimation", 1,
                                     &LQR::LocalizationCallback, this);
  sub_localtraj_ =
      pnh_.subscribe("/local_trajectory", 1, &LQR::TrajectoryCallback, this);
  sub_steerfeedback_ =
      pnh_.subscribe("/rock_can/steer_feedback", 1, &LQR::SteerCallback, this);
  sub_speedfeedback_ =
      pnh_.subscribe("/rock_can/speed_feedback", 1, &LQR::SpeedCallback, this);
  sub_stager_mode =
      pnh_.subscribe("/stager_mode", 1, &LQR::StagerModeCallback, this);
  pub_steer_cmd_ =
      pnh_.advertise<cyber_msgs::steercmd>("/rock_can/steer_command", 10);

  pub_lat_error_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/lat_error", 10);
  pub_lat_error_rate_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/lat_error_rate", 10);
  pub_heading_error_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/heading_error", 10);
  pub_heading_error_rate_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/heading_error_rate", 10);
  pub_point_marker_ =
      pnh_.advertise<visualization_msgs::MarkerArray>("/visualization/LQR", 10);
  pub_lqr_output_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/lqr_output", 10);
  pub_filter_lqr_output_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/filter_output", 10);
  pub_current_speed_ =
      pnh_.advertise<std_msgs::Float32>("/lqr_debug/current_speed", 10);

  ros::MultiThreadedSpinner spinner(4);

  spinner.spin();
}

LQR::~LQR() {}

void LQR::load_params() {
  pnh_.param<double>("filter_param_", filter_param_, 0.6);
  pnh_.param<double>("wheelbase_", wheelbase_, 2.65);
  AINFO << "wheel_base : " << wheelbase_;
  pnh_.param<double>("k_wheel2steering", k_wheel2steering_, 15.58);
  pnh_.param<double>("max_delta_steering_degree", max_delta_steering_degree_,
                     10.0);
  pnh_.param<double>("max_steering_degree", max_steering_degree_, 430.0);
  pnh_.param<double>("max_wheel_degree", max_wheel_degree_, 30.0);
  pnh_.param<double>("wheel_zero_", wheel_zero_, 0.0);

  pnh_.param<double>("LQR/cf", model_configs_.cf, 155494.663);
  pnh_.param<double>("LQR/cr", model_configs_.cr, 155494.663);
  pnh_.param<double>("LQR/eps", model_configs_.eps, 0.01);
  pnh_.param<double>("LQR/mass_fl", model_configs_.mass_fl, 520);
  pnh_.param<double>("LQR/mass_fr", model_configs_.mass_fr, 520);
  pnh_.param<double>("LQR/mass_rl", model_configs_.mass_rl, 520);
  pnh_.param<double>("LQR/mass_rr", model_configs_.mass_rr, 520);
  pnh_.param<double>("LQR/max_iteration", model_configs_.max_iteration, 300);
  pnh_.param<double>("LQR/ts", model_configs_.ts, 0.02);
  const double mass_front = model_configs_.mass_fl + model_configs_.mass_fr;
  const double mass_rear = model_configs_.mass_rl + model_configs_.mass_rr;
  mass_ = mass_front + mass_rear;
  lf_ = wheelbase_ * (1.0 - mass_front / mass_);
  lr_ = wheelbase_ * (1.0 - mass_rear / mass_);
  iz_ = lf_ * lf_ * mass_front + lr_ * lr_ * mass_rear;

  pnh_.param<double>("LQR/weight_of_lat_error", matrix_q_(0, 0), 0.05);
  pnh_.param<double>("LQR/weight_of_lat_error_rate", matrix_q_(1, 1), 0.0);
  pnh_.param<double>("LQR/weight_of_heading_error", matrix_q_(2, 2), 1.0);
  pnh_.param<double>("LQR/weight_of_heading_error_rate", matrix_q_(3, 3), 0.0);
  pnh_.param<double>("LQR/weight_of_delta", matrix_r_(0, 0), 1.0);
  pnh_.param<double>("LQR/look_forward_dis", look_forward_distance_, 7.0);
  pnh_.param<double>("LQR/reverse_look_forward_dis",
                     reverse_look_forward_distance_, 4.0);
  pnh_.param<double>("LQR/reverse_weight_of_lat_error", matrix_reverse_q_(0, 0),
                     0.05);
  pnh_.param<double>("LQR/reverse_weight_of_lat_error_rate",
                     matrix_reverse_q_(1, 1), 0.0);
  pnh_.param<double>("LQR/reverse_weight_of_heading_error",
                     matrix_reverse_q_(2, 2), 3.0);
  pnh_.param<double>("LQR/reverse_weight_of_heading_error_rate",
                     matrix_reverse_q_(3, 3), 0.0);
}

void LQR::matrix_init() {
  matrix_a_(0, 1) = 1.0;
  matrix_a_(1, 2) = (model_configs_.cf + model_configs_.cr) / mass_;
  matrix_a_(2, 3) = 1.0;
  matrix_a_(3, 2) = (lf_ * model_configs_.cf - lr_ * model_configs_.cr) / iz_;

  matrix_a_coeff_(1, 1) = -(model_configs_.cf + model_configs_.cr) / mass_;
  matrix_a_coeff_(1, 3) =
      (lr_ * model_configs_.cr - lf_ * model_configs_.cf) / mass_;
  matrix_a_coeff_(3, 1) =
      (lr_ * model_configs_.cr - lf_ * model_configs_.cf) / iz_;
  matrix_a_coeff_(3, 3) =
      -1.0 * (lf_ * lf_ * model_configs_.cf + lr_ * lr_ * model_configs_.cr) /
      iz_;

  matrix_b_(1, 0) = model_configs_.cf / mass_;
  matrix_b_(3, 0) = lf_ * model_configs_.cf / iz_;
  matrix_bd_ = matrix_b_ * model_configs_.ts;
}

// void LQR::update_target_point() {
//   const double current_x = current_pose_.x;
//   const double current_y = current_pose_.y;
//   const double current_yaw = current_pose_.yaw;

//   Tmp_param last_trajectory;
//   last_trajectory.tmp_current_point = 0;
//   last_trajectory.tmp_change_lane_point = 0;
//   last_trajectory.tmp_mean_kappa = global_param_.tmp_mean_kappa;
//   last_trajectory.tmp_taget_trajectory = global_param_.tmp_taget_trajectory;
//   if (last_trajectory.tmp_taget_trajectory.size() == 0) return;

//   double ref_distance = 0.0;

//   double temp_dis = abs(
//       sqrt(pow(current_x -
//                    last_trajectory
//                        .tmp_taget_trajectory[last_trajectory.tmp_current_point]
//                        .point.position.x,
//                2) +
//            pow(current_y -
//                    last_trajectory
//                        .tmp_taget_trajectory[last_trajectory.tmp_current_point]
//                        .point.position.y,
//                2)) -
//       ref_distance);
//   for (int i = last_trajectory.tmp_current_point + 1;
//        i < last_trajectory.tmp_taget_trajectory.size(); i++) {
//     double next_dis = abs(
//         sqrt(pow(current_x -
//                      last_trajectory.tmp_taget_trajectory[i].point.position.x,
//                  2) +
//              pow(current_y -
//                      last_trajectory.tmp_taget_trajectory[i].point.position.y,
//                  2)) -
//         ref_distance);

//     if (next_dis <= temp_dis) {
//       last_trajectory.tmp_current_point = i;
//       temp_dis = next_dis;
//     } else
//       break;
//   }

//   int further_current_point = last_trajectory.tmp_current_point;
//   for (int i = last_trajectory.tmp_current_point + 1;
//        i < last_trajectory.tmp_current_point + 20; i++) {
//     if (i >= last_trajectory.tmp_taget_trajectory.size()) break;
//     double next_dis = abs(
//         sqrt(pow(current_x -
//                      last_trajectory.tmp_taget_trajectory[i].point.position.x,
//                  2) +
//              pow(current_y -
//                      last_trajectory.tmp_taget_trajectory[i].point.position.y,
//                  2)) -
//         ref_distance);
//     if (next_dis < temp_dis) {
//       further_current_point = i;
//       temp_dis = next_dis;
//     }
//   }
//   if (further_current_point != last_trajectory.tmp_current_point) {
//     last_trajectory.tmp_current_point = further_current_point;
//     ROS_INFO("Use Further Current Point!");
//   }

//   auto traj_point =
//       last_trajectory.tmp_taget_trajectory[last_trajectory.tmp_current_point];
//   target_pose_.x = traj_point.point.position.x;
//   target_pose_.y = traj_point.point.position.y;
//   target_pose_.yaw = traj_point.heading;
//   target_pose_.kappa = traj_point.kappa;
//   target_pose_.linear_v = traj_point.velocity;
//   target_pose_.angular_v = 0.0;
// }

void LQR::compute_lat_error() {
  cyber_msgs::LocalTrajPoint target_point;
  if (gear_ == vehicle_gear_feedback::R) {
    target_point = QueryNearestPointByPosition(current_pose_.x, current_pose_.y,
                                               reverse_look_forward_distance_);
  } else {
    target_point = QueryNearestPointByPosition(current_pose_.x, current_pose_.y,
                                               look_forward_distance_);
  }

  // target_point = QueryNearestPointByRelativeTime(query_relative_time_);

  const double dx = current_pose_.x - target_point.position.x;
  const double dy = current_pose_.y - target_point.position.y;

  const double cos_target_heading = std::cos(target_point.theta);
  const double sin_target_heading = std::sin(target_point.theta);
  lateral_error_ = cos_target_heading * dy - sin_target_heading * dx;
  ref_heading_ = target_point.theta;
  heading_error_ =
      cyberc3::common::math::NormalizeAngle(current_pose_.yaw - ref_heading_);

  double lookahead_station = 0.0;
  double lookback_station = 0.0;
  if (std::fabs(current_pose_.angular_v) > low_speed_bound_) {
    lookahead_station = lookahead_station_high_speed_;
    lookback_station = lookback_station_high_speed_;
  } else if (std::fabs(current_pose_.linear_v) <
             low_speed_bound_ - low_speed_window_) {
    lookahead_station = lookahead_station_low_speed_;
    lookback_station = lookback_station_low_speed_;
  } else {
    lookahead_station = cyberc3::common::math::lerp(
        lookahead_station_low_speed_, low_speed_bound_ - low_speed_window_,
        lookahead_station_high_speed_, low_speed_bound_,
        std::fabs(current_pose_.linear_v));
    lookback_station = cyberc3::common::math::lerp(
        lookback_station_low_speed_, low_speed_bound_ - low_speed_window_,
        lookback_station_high_speed_, low_speed_bound_,
        std::fabs(current_pose_.linear_v));
  }

  auto lookahead_point = QueryNearestPointByRelativeTime(
      target_point.t +
      lookahead_station / (std::max(std::fabs(current_pose_.linear_v), 0.1) *
                           std::cos(heading_error_)));

  if (gear_ == vehicle_gear_feedback::R) {
    lateral_error_feedback_ =
        lateral_error_ - lookahead_station * std::sin(heading_error_);
    heading_error_feedback_ = heading_error_;
  } else {
    lateral_error_feedback_ =
        lateral_error_ + lookahead_station * std::sin(heading_error_);
    heading_error_feedback_ = cyberc3::common::math::NormalizeAngle(
        heading_error_ + target_point.theta - lookahead_point.theta);
  }

  lateral_error_rate_ = current_pose_.linear_v * std::sin(heading_error_);
  if (gear_ == vehicle_gear_feedback::R) {
    heading_rate_ = -current_pose_.angular_v;
  } else {
    heading_rate_ = current_pose_.angular_v;
  }
  ref_heading_rate_ = target_point.kappa * target_point.velocity;

  heading_error_rate_ = heading_rate_ - ref_heading_rate_;

  ref_curvature_ = target_point.kappa;

#pragma region Visualization_Points in Rviz
  int point_id = 0;
  visualization_msgs::Marker point;
  visualization_msgs::MarkerArray vis_points;
  point.header.stamp = ros::Time::now();
  point.header.frame_id = "world";
  point.scale.x = 1.0;
  point.scale.y = 0.3;
  point.scale.z = 0.3;
  point.action = visualization_msgs::Marker::ADD;
  point.type = visualization_msgs::Marker::ARROW;
  point.lifetime = ros::Duration(0.15);
  point.id = point_id++;
  point.color.r = 0.0;
  point.color.g = 0.0;
  point.color.b = 1.0;
  point.color.a = 2.0;
  point.pose.position.x = current_pose_.x;
  point.pose.position.y = current_pose_.y;
  point.pose.position.z = 0.0;
  point.pose.orientation = tf::createQuaternionMsgFromYaw(current_pose_.yaw);
  vis_points.markers.emplace_back(point);

  point.header.stamp = ros::Time::now();
  point.header.frame_id = "world";
  point.scale.x = 1.0;
  point.scale.y = 0.3;
  point.scale.z = 0.3;
  point.action = visualization_msgs::Marker::ADD;
  point.type = visualization_msgs::Marker::ARROW;
  point.lifetime = ros::Duration(0.15);
  point.id = point_id++;
  point.color.r = 1.0;
  point.color.g = 0.0;
  point.color.b = 0.0;
  point.color.a = 1.0;
  point.pose.position.x = target_point.position.x;
  point.pose.position.y = target_point.position.y;
  point.pose.position.z = 0.0;
  point.pose.orientation = tf::createQuaternionMsgFromYaw(target_point.theta);
  vis_points.markers.emplace_back(point);

  // point.header.stamp = ros::Time::now();
  // point.header.frame_id = "world";
  // point.scale.x = 0.1;
  // point.scale.y = 0.1;
  // point.scale.z = 4.0;
  // point.action = visualization_msgs::Marker::ADD;
  // point.type = visualization_msgs::Marker::CYLINDER;
  // point.lifetime = ros::Duration(1.5);
  // point.id = point_id++;
  // point.color.r = 0.0;
  // point.color.g = 0.0;
  // point.color.b = 1.0;
  // point.color.a = 1.0;
  // point.pose.position.x = lookahead_point.position.x;
  // point.pose.position.y = lookahead_point.position.y;
  // point.pose.position.z = 0.0;
  // point.pose.orientation =
  //     tf::createQuaternionMsgFromYaw(lookahead_point.theta);
  // vis_points.markers.emplace_back(point);

  pub_point_marker_.publish(vis_points);

#pragma endregion
}

void LQR::update_matrix() {
  double cf = 0.0;
  double cr = 0.0;
  double v;
  double minimum_speed_protection = 0.1;

  //倒档
  if (gear_ == vehicle_gear_feedback::R) {
    v = min(current_pose_.linear_v, -minimum_speed_protection);
    cf = -model_configs_.cf;
    cr = -model_configs_.cr;
    matrix_a_(0, 1) = 0.0;
    matrix_a_coeff_(0, 2) = 1.0;
    matrix_a_(0, 2) = matrix_a_coeff_(0, 2) * v;
  } else {
    v = max(current_pose_.linear_v, minimum_speed_protection);
    cf = model_configs_.cf;
    cr = model_configs_.cr;
    matrix_a_(0, 1) = 1.0;
    matrix_a_coeff_(0, 2) = 0.0;
    matrix_a_(0, 2) = 0.0;
  }
  // matrix_a_(0, 1) = 1.0;
  matrix_a_(1, 2) = (cf + cr) / mass_;
  matrix_a_(2, 3) = 1.0;
  matrix_a_(3, 2) = (lf_ * cf - lr_ * cr) / iz_;

  matrix_a_coeff_(1, 1) = -(cf + cr) / mass_;
  matrix_a_coeff_(1, 3) = (lr_ * cr - lf_ * cf) / mass_;
  matrix_a_coeff_(3, 1) = (lr_ * cr - lf_ * cf) / iz_;
  matrix_a_coeff_(3, 3) = -1.0 * (lf_ * lf_ * cf + lr_ * lr_ * cr) / iz_;

  matrix_b_(1, 0) = cf / mass_;
  matrix_b_(3, 0) = lf_ * cf / iz_;
  matrix_bd_ = matrix_b_ * model_configs_.ts;

  matrix_a_(1, 1) = matrix_a_coeff_(1, 1) / v;
  matrix_a_(1, 3) = matrix_a_coeff_(1, 3) / v;
  matrix_a_(3, 1) = matrix_a_coeff_(3, 1) / v;
  matrix_a_(3, 3) = matrix_a_coeff_(3, 3) / v;

  Matrix matrix_i = Matrix::Identity(matrix_a_.cols(), matrix_a_.cols());
  matrix_ad_ = (matrix_i - model_configs_.ts * 0.5 * matrix_a_).inverse() *
               (matrix_i + model_configs_.ts * 0.5 * matrix_a_);
}

void LQR::update_state() {
  // //将车辆坐标从后轴中心转移到车辆质心处
  // double current_mass_x = current_pose_.x + lr_ * cos(current_pose_.yaw);
  // double current_mass_y = current_pose_.y + lr_ * sin(current_pose_.yaw);
  // double target_mass_x = target_pose_.x + lr_ * cos(target_pose_.yaw);
  // double target_mass_y = target_pose_.y + lr_ * sin(target_pose_.yaw);
  // double dx = current_mass_x - target_mass_x;
  // double dy = current_mass_y - target_mass_y;

  // const double cos_target_heading = cos(target_pose_.yaw);
  // const double sin_target_heading = sin(target_pose_.yaw);

  // double lat_error = cos_target_heading * dy - sin_target_heading * dx;
  // double heading_error = cyberc3::common::math::NormalizeAngle(
  //     current_pose_.yaw - target_pose_.yaw);

  // double heading_rate = current_pose_.angular_v;
  // double ref_heading_rate = target_pose_.linear_v * target_pose_.kappa;

  // double heading_error_rate = heading_rate - ref_heading_rate;

  // double lat_error_dot = current_pose_.linear_v * sin(heading_error);

  // matrix_state_(0, 0) = lat_error;
  // matrix_state_(2, 0) = heading_error;
  // matrix_state_(1, 0) = lat_error_dot;
  // matrix_state_(3, 0) = heading_error_rate;
  matrix_state_(1, 0) = lateral_error_rate_;
  matrix_state_(3, 0) = heading_error_rate_;
  if (enable_lookahead_back_control_) {
    matrix_state_(0, 0) = lateral_error_feedback_;
    matrix_state_(2, 0) = heading_error_feedback_;
  } else {
    matrix_state_(0, 0) = lateral_error_;
    matrix_state_(2, 0) = heading_error_;
  }
  std_msgs::Float32 pub_msg;
  pub_msg.data = matrix_state_(0, 0);
  pub_lat_error_.publish(pub_msg);
  pub_msg.data = matrix_state_(1, 0);
  pub_lat_error_rate_.publish(pub_msg);
  pub_msg.data = matrix_state_(2, 0);
  pub_heading_error_.publish(pub_msg);
  pub_msg.data = matrix_state_(3, 0);
  pub_heading_error_rate_.publish(pub_msg);
}

void LQR::compute_control_command() {
  if (traj_updated_ == false) return;
  // update_target_point();
  compute_lat_error();

  update_state();

  update_matrix();

  //倒档
  if (gear_ == vehicle_gear_feedback::R) {
    cyberc3::common::math::SolveLQRProblem(
        matrix_ad_, matrix_bd_, matrix_reverse_q_, matrix_r_,
        model_configs_.eps, model_configs_.max_iteration, &matrix_k_);
  } else {
    cyberc3::common::math::SolveLQRProblem(
        matrix_ad_, matrix_bd_, matrix_q_, matrix_r_, model_configs_.eps,
        model_configs_.max_iteration, &matrix_k_);
  }

  const double steer_wheel_rad_feedback = -(matrix_k_ * matrix_state_)(0, 0);
  // const double steer_wheel_rad_feedback =
  //     -(matrix_k_(0, 0) * matrix_state_(0, 0) +
  //       matrix_k_(0, 1) * matrix_state_(1, 0));
  const double steer_wheel_degree_feedback =
      steer_wheel_rad_feedback * 180 / M_PI;
  AINFO << "wheel_degree_feedback(lqr output) ： "
        << steer_wheel_degree_feedback;
  // const double steer_wheel_rad_forward = compute_feed_forward(
  //     global_param_
  //         .tmp_mean_kappa);
  //         //用整条轨迹的平均曲率算前馈控制量，代替只用目标点曲率算前馈量的方法
  const double steer_wheel_rad_forward = compute_feed_forward(ref_curvature_);
  const double steer_wheel_degree_forward =
      steer_wheel_rad_forward * 180 / M_PI;
  AINFO << "wheel_degree_forward(forward output) :  "
        << steer_wheel_degree_forward;

  double steer_wheel_rad_feedback_augment = 0.0;
  if (enable_leadlag_control_) {
    if (std::fabs(current_pose_.linear_v) < low_speed_bound_) {
      steer_wheel_rad_feedback_augment =
          leadlag_controller_.Control(-matrix_state_(0, 0), model_configs_.ts);
      if (std::fabs(current_pose_.linear_v) >
          low_speed_bound_ - low_speed_window_) {
        // Within the low-high speed transition window, linerly
        // interplolate the
        // augment control gain for "soft" control switch
        steer_wheel_rad_feedback_augment = cyberc3::common::math::lerp(
            steer_wheel_rad_feedback_augment,
            low_speed_bound_ - low_speed_window_, 0.0, low_speed_bound_,
            std::fabs(current_pose_.linear_v));
      }
    }
  }

  double steer_wheel_degree_feedback_augment =
      steer_wheel_rad_feedback_augment * 180 / M_PI;

  AINFO << "wheel_degree_augment(leadlag output) : "
        << steer_wheel_degree_feedback_augment;

  current_wheel_rad_ = steer_wheel_rad_feedback + steer_wheel_rad_forward +
                       steer_wheel_rad_feedback_augment;
  // current_wheel_degree_ = steer_wheel_degree_feedback +
  //                         steer_wheel_degree_forward +
  //                         steer_wheel_degree_feedback_augment + wheel_zero_;
  current_wheel_degree_ = steer_wheel_degree_feedback;

  final_steering_degree_ = Wheel2Steering(current_wheel_degree_) + wheel_zero_;

  // if (abs(final_steering_degree_ - former_steering_degree_) >
  //     max_delta_steering_degree_) {
  //   (final_steering_degree_ - former_steering_degree_ > 0)
  //       ? (final_steering_degree_ =
  //              former_steering_degree_ + max_delta_steering_degree_)
  //       : (final_steering_degree_ =
  //              former_steering_degree_ - max_delta_steering_degree_);
  // }

  // if (final_steering_degree_ > max_steering_degree_)
  //   final_steering_degree_ = max_steering_degree_;
  // else if (final_steering_degree_ < -max_steering_degree_)
  //   final_steering_degree_ = -max_steering_degree_;

  // final_steering_degree_ = filter_param_ * final_steering_degree_ +
  //                          (1.0 - filter_param_) * former_steering_degree_;
  // final_steering_degree_ = digital_filter_.Filter(final_steering_degree_);

  AINFO << "final_output : " << final_steering_degree_;

  former_steering_degree_ = final_steering_degree_;

#pragma region Show_some_details
  AINFO << "K0 : " << matrix_k_(0, 0);
  AINFO << "K1 : " << matrix_k_(0, 1);
  AINFO << "K2 : " << matrix_k_(0, 2);
  AINFO << "K3 : " << matrix_k_(0, 3);
  AINFO << "lat_error : " << lateral_error_;
  AINFO << "lat_error_rate : " << lateral_error_rate_;
  AINFO << "heading_error : " << heading_error_;
  AINFO << "heading_error_rate : " << heading_error_rate_;
  AINFO << "heading_rate : " << heading_rate_;
  AINFO << "ref_heading_rate : " << ref_heading_rate_;
  AINFO << "contribution of lat_error : "
        << Wheel2Steering(-(matrix_k_(0, 0) * matrix_state_(0, 0)) * 180 /
                          M_PI);
  AINFO << "contribution of lat_error_rate : "
        << Wheel2Steering(-(matrix_k_(0, 1) * matrix_state_(1, 0)) * 180 /
                          M_PI);
  AINFO << "contribution of heading_error : "
        << Wheel2Steering(-(matrix_k_(0, 2) * matrix_state_(2, 0)) * 180 /
                          M_PI);
  AINFO << "contribution of heading_error_rate : "
        << Wheel2Steering(-(matrix_k_(0, 3) * matrix_state_(3, 0)) * 180 /
                          M_PI);
  AINFO << "final_output : " << final_steering_degree_;
  std_msgs::Float32 filter_output;
  filter_output.data = digital_filter_.Filter(final_steering_degree_);
  pub_filter_lqr_output_.publish(filter_output);
  std_msgs::Float32 lqr_output;
  lqr_output.data = final_steering_degree_;
  pub_lqr_output_.publish(lqr_output);

#pragma endregion

  // update steer_cmd
  steer_cmd_.enable_auto_steer = true;
  steer_cmd_.is_updated = true;
  steer_cmd_.steer_cmd = final_steering_degree_;
  pub_steer_cmd_.publish(steer_cmd_);
}

double LQR::compute_feed_forward(double ref_curature) const {
  const double kv = lr_ * mass_ / model_configs_.cf / wheelbase_ -
                    lf_ * mass_ / model_configs_.cr / wheelbase_;
  const double v = current_pose_.linear_v;
  double steer_angle_feedforwardterm;
  if (gear_ == vehicle_gear_feedback::R) {
    steer_angle_feedforwardterm = wheelbase_ * ref_curvature_;
  }
  steer_angle_feedforwardterm =
      (wheelbase_ * ref_curature + kv * v * v * ref_curature -
       matrix_k_(0, 2)) *
      (lr_ * ref_curature -
       lf_ * mass_ * v * v * ref_curature / model_configs_.cr / wheelbase_);
  return steer_angle_feedforwardterm;
}

void LQR::TrajectoryCallback(
    const cyber_msgs::LocalTrajList::ConstPtr &traj_ptr) {
  if (traj_ptr->points.size() == 0) return;
  cnt_ = 0;
  target_trajectory_.clear();
  double mean_kappa = 0.0;  //轨迹的平均曲率
  target_traj_.points.clear();
  target_traj_.header = traj_ptr->header;
  for (auto iter = traj_ptr->points.begin(); iter != traj_ptr->points.end();
       iter++) {
    TrajPoint temp;
    temp.point.position = iter->position;
    temp.point.orientation = iter->orientation;
    temp.heading = iter->theta;
    temp.kappa = iter->kappa;
    temp.velocity = iter->velocity;

    target_trajectory_.emplace_back(temp);
    mean_kappa += iter->kappa;
    target_traj_.points.emplace_back(*iter);
  }
  for (auto &point : target_traj_.points) {
    ComputeCOMPosition(point, lf_);
  }
  mean_kappa /= traj_ptr->points.size();
  global_param_.tmp_taget_trajectory = target_trajectory_;
  global_param_.tmp_mean_kappa = mean_kappa;
  traj_updated_ = true;
  std::cout << "total points in trajectory : " << traj_ptr->points.size()
            << std::endl;
}

void LQR::LocalizationCallback(
    const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in) {
  cnt_++;
  current_pose_.x = pose_in->pose.position.x;
  current_pose_.y = pose_in->pose.position.y;
  current_pose_.yaw = tf::getYaw(pose_in->pose.orientation);
  if (pose_in->velocity.linear.x >= 0.0)
    current_pose_.linear_v = std::max(pose_in->velocity.linear.x, 1.0);
  else
    current_pose_.linear_v = std::min(pose_in->velocity.linear.x, -1.0);
  current_pose_.angular_v = pose_in->velocity.angular.z;
  std_msgs::Float32 speed_msg;
  speed_msg.data = pose_in->velocity.linear.x;
  pub_current_speed_.publish(speed_msg);
  //转换成车辆质心坐标
  current_pose_.x = current_pose_.x + lr_ * std::cos(current_pose_.yaw);
  current_pose_.y = current_pose_.y + lr_ * std::sin(current_pose_.yaw);
  if (cnt_ <= 50)
    compute_control_command();
  else {
    final_steering_degree_ = 0.0;
    digital_filter_.reset_values();
  }
}

void LQR::SteerCallback(const cyber_msgs::SteerFeedback::ConstPtr &msg) {
  double steer = msg->SteerAngle;
  wheel_degree_feedback_ = Steering2Wheel(steer);
  wheel_rad_feedback_ = current_wheel_degree_ * 0.01745;
}

void LQR::SpeedCallback(const cyber_msgs::SpeedFeedback::ConstPtr &msg) {
  gear_ = msg->gear;
}

void LQR::StagerModeCallback(const std_msgs::Int8 mode_in) {
  stager_mode_ = mode_in.data;
}

void LQR::configCallback(lqr::lqrConfig &config, uint32_t level) {
  matrix_q_(0, 0) = config.weight_of_lat_error;
  matrix_q_(1, 1) = config.weight_of_lat_error_rate;
  matrix_q_(2, 2) = config.weight_of_heading_error;
  matrix_q_(3, 3) = config.weight_of_heading_error_rate;
  matrix_r_(0, 0) = config.weight_of_control;
  filter_param_ = config.filter_param;
  look_forward_distance_ = config.look_forward_dis;
  std::cout << "weight_of_lat_error\t" << config.weight_of_lat_error
            << std::endl;
  std::cout << "weight_of_lat_error_rate\t" << config.weight_of_lat_error_rate
            << std::endl;
  std::cout << "weight_of_heading_error\t" << config.weight_of_heading_error
            << std::endl;
  std::cout << "weight_of_heading_error_rate\t"
            << config.weight_of_heading_error_rate << std::endl;
  std::cout << "weight_of_control\t" << config.weight_of_control << std::endl;
  std::cout << "filter_param\t" << config.filter_param << std::endl;
  std::cout << "look_forward_dis\t" << config.look_forward_dis << std::endl;
}

double LQR::Steering2Wheel(double steering_angle) {
  double wheel_angle;
  wheel_angle = steering_angle / k_wheel2steering_;
  return wheel_angle;
}

double LQR::Wheel2Steering(double wheel_angle) {
  double steering_angle;
  steering_angle = wheel_angle * k_wheel2steering_;
  return steering_angle;
}

double LQR::PointDistanceSquare(const cyber_msgs::LocalTrajPoint &point,
                                const double x, const double y) {
  const double dx = point.position.x - x;
  const double dy = point.position.y - y;
  return dx * dx + dy * dy;
}

cyber_msgs::LocalTrajPoint LQR::QueryNearestPointByRelativeTime(
    const double t) {
  auto func_comp = [](const cyber_msgs::LocalTrajPoint &point,
                      const double relative_time) {
    return point.t < relative_time;
  };

  auto it_low = std::lower_bound(target_traj_.points.begin(),
                                 target_traj_.points.end(), t, func_comp);

  if (it_low == target_traj_.points.begin()) {
    return target_traj_.points.front();
  }

  if (it_low == target_traj_.points.end()) {
    return target_traj_.points.back();
  }

  auto it_lower = it_low - 1;
  if (it_low->t - t < t - it_lower->t) {
    return *it_low;
  }
  return *it_lower;
}

cyber_msgs::LocalTrajPoint LQR::QueryNearestPointByPosition(
    const double x, const double y, const double distance) {
  double d_min = std::fabs(
      std::sqrt(PointDistanceSquare(target_traj_.points.front(), x, y)) -
      distance);
  size_t index_min = 0;

  for (size_t i = 1; i < target_traj_.points.size(); ++i) {
    double d_temp =
        std::fabs(std::sqrt(PointDistanceSquare(target_traj_.points[i], x, y)) -
                  distance);
    if (d_temp < d_min) {
      d_min = d_temp;
      index_min = i;
    }
  }
  return target_traj_.points[index_min];
}

void LQR::ComputeCOMPosition(cyber_msgs::LocalTrajPoint &point,
                             double rear_to_com_distance) {
  double x = point.position.x;
  double y = point.position.y;
  double theta = point.theta;
  point.position.x = x + rear_to_com_distance * std::cos(theta);
  point.position.y = y + rear_to_com_distance * std::sin(theta);
}

}  // namespace LQR
}  // namespace controller

int main(int argc, char **argv) {
  ros::init(argc, argv, "LQR");
  controller::LQR::LQR lqr_controller;
  return 0;
}
