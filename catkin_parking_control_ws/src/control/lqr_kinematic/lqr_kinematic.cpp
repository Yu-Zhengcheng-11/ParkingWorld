#include "lqr_kinematic.h"

namespace controller {
namespace LQR_kinematic {
LQR_kinematic::LQR_kinematic():pnh_("~") {
    pnh_.param<double>("wheelbase_", wheelbase_, 2.65);
    pnh_.param<double>("max_steering_degree", max_steering_degree_, 430.0);
    pnh_.param<double>("k_wheel2steering", k_wheel2steering_, 15.58);
    matrix_state_ = Matrix::Zero(state_size_, 1);
    matrix_a_ = Matrix::Zero(state_size_, state_size_);
    matrix_ad_ = Matrix::Zero(state_size_, state_size_);
    matrix_b_ = Matrix::Zero(state_size_, control_size_);
    matrix_bd_ = Matrix::Zero(state_size_, control_size_);
    matrix_q_ = Matrix::Zero(state_size_, state_size_);
    matrix_r_ = Matrix::Identity(control_size_, control_size_);
    matrix_k_ = Matrix::Zero(control_size_, state_size_);

    pnh_.param<double>("lqr_kinematic/look_forward_dis",look_forward_dis_, 3.0);
    pnh_.param<double>("lqr_kinematic/weight_of_x", matrix_q_(0, 0), 1.0);
    pnh_.param<double>("lqr_kinematic/weight_of_y", matrix_q_(1, 1), 1.0);
    pnh_.param<double>("lqr_kinematic/weight_of_yaw", matrix_q_(2, 2), 1.0);
    pnh_.param<double>("lqr_kinematic/weight_of_steer", matrix_r_(0, 0), 0.9);
    pnh_.param<double>("lqr_kinematic/weight_of_speed", matrix_r_(1, 1), 0.3);
    pnh_.param<double>("lqr_kinematic/eps", lqr_eps_, 0.01);
    pnh_.param<int>("lqr_kinematic/max_iter", max_iter_, 150);
    // matrix_q_(0, 0) = 1.0;
    // matrix_q_(1, 1) = 1.0;
    // matrix_q_(2, 2) = 1.0;
    // matrix_r_(0, 0) = 0.9;
    // matrix_r_(1, 1) = 0.3;
    sub_localization_ = pnh_.subscribe("/localization/estimation", 1,
                                        &LQR_kinematic::LocalizationCallback, this);
    sub_localtraj_ = pnh_.subscribe("/local_trajectory", 1, &LQR_kinematic::TrajectoryCallback, this);
    pub_steer_cmd_ =
      pnh_.advertise<cyber_msgs::steercmd>("/rock_can/steer_command", 10);
    ros::spin();

}
LQR_kinematic::~LQR_kinematic(){}

void LQR_kinematic::LocalizationCallback(
    const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in) {
        current_pose_.x = pose_in->pose.position.x;
        current_pose_.y = pose_in->pose.position.y;
        current_pose_.yaw = tf::getYaw(pose_in->pose.orientation);
        current_pose_.linear_v = pose_in->velocity.linear.x;
        current_pose_.angular_v = pose_in->velocity.angular.z;
        compute_control_command();
}

void LQR_kinematic::TrajectoryCallback(
    const cyber_msgs::LocalTrajList::ConstPtr &traj_ptr) {
        if (traj_ptr->points.size() == 0) return;
        target_traj_.points.clear();
        target_traj_.header = traj_ptr->header;
        for (auto iter = traj_ptr->points.begin(); iter != traj_ptr->points.end(); iter++) {
            target_traj_.points.emplace_back(*iter);
        }
        traj_updated_ = true;
}

void LQR_kinematic::compute_control_command() {
    if (!traj_updated_) return;
    cyber_msgs::LocalTrajPoint target_point;
    target_point = QueryNearestPointByPosition(current_pose_.x, current_pose_.y, look_forward_dis_);
    double delta_x = current_pose_.x - target_point.position.x;
    double delta_y = current_pose_.y - target_point.position.y;
    double target_yaw = target_point.theta;
    double delta_yaw = current_pose_.yaw - target_yaw;
    if (delta_yaw <= -M_PI) delta_yaw += M_PI;
    if (delta_yaw >= M_PI) delta_yaw -= M_PI;
    double desire_Delta = atan(wheelbase_ * target_point.kappa);
    matrix_state_(0, 0) = delta_x;
    matrix_state_(1, 0) = delta_y;
    matrix_state_(2, 0) = delta_yaw;
    matrix_a_(0, 2) = - (target_point.velocity * sin(target_yaw));
    matrix_a_(1, 2) = (target_point.velocity * cos(target_yaw));
    Matrix matrix_i = Matrix::Identity(matrix_a_.cols(), matrix_a_.cols());
    matrix_ad_ = (matrix_i - Ts_ * 0.5 * matrix_a_).inverse() * (matrix_i + Ts_ * 0.5 * matrix_a_);
    matrix_b_(0, 1) = cos(target_yaw);
    matrix_b_(1, 1) = sin(target_yaw);
    matrix_b_(2, 0) = target_point.velocity / (wheelbase_ * cos(desire_Delta) * cos(desire_Delta));
    matrix_b_(2, 1) = tan(desire_Delta) / wheelbase_;
    matrix_bd_ = matrix_b_ * Ts_;
    common::math::SolveLQRProblem(matrix_ad_, matrix_bd_, matrix_q_,
                        matrix_r_, lqr_eps_, max_iter_, &matrix_k_);
  double wheel_rad = -(matrix_k_ * matrix_state_)(0, 0);
  wheel_rad += desire_Delta;
  double wheel_degree = wheel_rad / 0.01745;
  double steering_degree = wheel_degree * k_wheel2steering_;
  if (steering_degree >= max_steering_degree_) steering_degree = max_steering_degree_;
  if (steering_degree <= -max_steering_degree_) steering_degree = -max_steering_degree_;
  // update steer_cmd
  steer_cmd_.enable_auto_steer = true;
  steer_cmd_.is_updated = true;
  steer_cmd_.steer_cmd = steering_degree;
  pub_steer_cmd_.publish(steer_cmd_);
  std::cout << "degree:" << steering_degree << std::endl;
    
}

cyber_msgs::LocalTrajPoint LQR_kinematic::QueryNearestPointByPosition(
    const double x, const double y, const double distance) {
    double d_min = std::fabs(
        std::sqrt(PointDistanceSquare(target_traj_.points.front(), x, y)) - distance);
        size_t index_min = 0;
        for (size_t i = 1; i < target_traj_.points.size(); ++i) {
            double d_temp = 
               std::fabs(std::sqrt(PointDistanceSquare(target_traj_.points[i], x, y)) - distance);
            if (d_temp < d_min) {
                d_min = d_temp;
                index_min = i;
            }
        }
    std::cout << "index min:" << index_min << std::endl;
    return target_traj_.points[index_min];

}

double LQR_kinematic::PointDistanceSquare(const cyber_msgs::LocalTrajPoint &point,
                                const double x, const double y) {
  const double dx = point.position.x - x;
  const double dy = point.position.y - y;
  return dx * dx + dy * dy;
}

}
}
int main(int argc, char **argv) {
    ros::init(argc, argv, "lqr_kinematic");
    controller::LQR_kinematic::LQR_kinematic lqr;
    return 0;
}