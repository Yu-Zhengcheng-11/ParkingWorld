#include "parking_lqr.h"
#include "common/math/linear_interpolation.h"
#include "common/math/math_utils.h"

namespace cyberc3 {
namespace control {
LinearQuadratic::LinearQuadratic(const ros::NodeHandle& nh)
  : last_angle_error_(0.0), last_distance_error_(0.0) {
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

  LoadParams();
  InitMatrix();
}

/**
 * @brief 后轮反馈控制器计算车辆的前轮转角
 *
 * @param distance_error 距离误差
 * @param angle_error 角度误差
 * @param kappa 道路曲率
 * @param target_speed 期望车速
 * @param wheel_base 轴距
 * @return double 前轮转角，单位弧度
 */
double LinearQuadratic::ComputeSteer(double distance_error,
                                     double angle_error,
                                     double kappa,
                                     double target_speed) {
  lateral_error_ = distance_error;
  lateral_error_rate_ = 0.0;
  heading_error_ = angle_error;
  heading_error_rate_ = 0.0;

  matrix_state_(1, 0) = lateral_error_rate_;
  matrix_state_(3, 0) = heading_error_rate_;
  if (true) {
    matrix_state_(0, 0) = lateral_error_;
    matrix_state_(2, 0) = heading_error_;
  }
  is_reverse_ = target_speed < 0.0;
  UpdateMatrix(target_speed);
  if (is_reverse_) {
    cyberc3::common::math::SolveLQRProblem(matrix_ad_,
                                  matrix_bd_,
                                  matrix_reverse_q_,
                                  matrix_r_,
                                  model_configs_.eps,
                                  model_configs_.max_iteration,
                                  &matrix_k_);
  } else {
    cyberc3::common::math::SolveLQRProblem(matrix_ad_,
                                  matrix_bd_,
                                  matrix_q_,
                                  matrix_r_,
                                  model_configs_.eps,
                                  model_configs_.max_iteration,
                                  &matrix_k_);
  }
  const double steer_wheel_rad_feedback = -(matrix_k_ * matrix_state_)(0, 0);
#pragma region Show_some_details
  // AINFO << "K0 : " << matrix_k_(0, 0) << ",K1 : " << matrix_k_(0, 1)
  //       << ",K2 : " << matrix_k_(0, 2) << ",K3 : " << matrix_k_(0, 3);
  // AINFO << "lat_error[m]: " << lateral_error_
  //       << ",heading_error[rad]: " << heading_error_;
  // AINFO << "lat_error_rate : " << lateral_error_rate_;
  // AINFO << "heading_error_rate : " << heading_error_rate_;
  // AINFO << "heading_rate : " << heading_rate_;
  // AINFO << "ref_heading_rate : " << ref_heading_rate_;
  // << ",contribution of lat_error_rate[rad]: "
  // << -(matrix_k_(0, 1) * matrix_state_(1, 0))
  // << ",contribution of heading_error_rate[rad]: "
  // << -(matrix_k_(0, 3) * matrix_state_(3, 0));
  // AINFO << "contribution of lat_error[rad]: "
  //       << -(matrix_k_(0, 0) * matrix_state_(0, 0))
  //       << ",contribution of heading_error[rad]: "
  //       << -(matrix_k_(0, 2) * matrix_state_(2, 0));
  // AINFO << "steer_LQR_feedback[rad]: " << steer_wheel_rad_feedback;
#pragma endregion
  return steer_wheel_rad_feedback;
}

void LinearQuadratic::LoadParams() {
  wheelbase_ = 2.65;
  model_configs_.cf = 155494.663;
  model_configs_.cr = 155494.663;
  model_configs_.eps = 0.01;
  model_configs_.mass_fl = 520;
  model_configs_.mass_fr = 520;
  model_configs_.mass_rl = 520;
  model_configs_.mass_rr = 520;
  model_configs_.max_iteration = 800;
  model_configs_.ts = 0.02;
  const double mass_front = model_configs_.mass_fl + model_configs_.mass_fr;
  const double mass_rear = model_configs_.mass_rl + model_configs_.mass_rr;
  mass_ = mass_front + mass_rear;
  lf_ = wheelbase_ * (1.0 - mass_front / mass_);
  lr_ = wheelbase_ * (1.0 - mass_rear / mass_);
  iz_ = lf_ * lf_ * mass_front + lr_ * lr_ * mass_rear;

  matrix_q_(0, 0) = 0.05; // 0.05
  matrix_q_(1, 1) = 0.0;
  matrix_q_(2, 2) = 0.3; // 1.0
  matrix_q_(3, 3) = 0.0;
  matrix_r_(0, 0) = 1.0;
  matrix_reverse_q_(0, 0) = 0.2; // 0.05
  matrix_reverse_q_(1, 1) = 0.0;
  matrix_reverse_q_(2, 2) = 1.0;
  matrix_reverse_q_(3, 3) = 0.0;
}

void LinearQuadratic::InitMatrix() {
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
    -1.0 * (lf_ * lf_ * model_configs_.cf + lr_ * lr_ * model_configs_.cr)
    / iz_;

  matrix_b_(1, 0) = model_configs_.cf / mass_;
  matrix_b_(3, 0) = lf_ * model_configs_.cf / iz_;
  matrix_bd_ = matrix_b_ * model_configs_.ts;
}

void LinearQuadratic::UpdateMatrix(const double target_speed) {
  double cf = 0.0;
  double cr = 0.0;
  double v;
  const double minimum_speed_protection = 1.0; // 0.1

  //倒档
  if (is_reverse_) {
    v = std::min(target_speed, -minimum_speed_protection);
    cf = -model_configs_.cf;
    cr = -model_configs_.cr;
    matrix_a_(0, 1) = 0.0;
    matrix_a_coeff_(0, 2) = 1.0;
    matrix_a_(0, 2) = matrix_a_coeff_(0, 2) * v;
  } else {
    v = std::max(target_speed, minimum_speed_protection);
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
  matrix_ad_ = (matrix_i - model_configs_.ts * 0.5 * matrix_a_).inverse()
               * (matrix_i + model_configs_.ts * 0.5 * matrix_a_);
}

double LinearQuadratic::ComputeFeedForward(double ref_curvature,
                                           double current_speed_mps) const {
  const double kv = lr_ * mass_ / model_configs_.cf / wheelbase_
                    - lf_ * mass_ / model_configs_.cr / wheelbase_;
  const double v = current_speed_mps;
  if (current_speed_mps < 0.0) {
    return wheelbase_ * ref_curvature;
  }
  const double steer_feedforward = wheelbase_ * ref_curvature
                                   + kv * v * v * ref_curvature
                                   - matrix_k_(0, 2)
                                       * (lr_ * ref_curvature
                                          - lf_ * mass_ * v * v * ref_curvature
                                              / model_configs_.cr / wheelbase_);
  return steer_feedforward;
}
}
}
