//
// zhu-hu 2021.05.08
//
#include "mpc_controller.h"

/*##########################################

Model for kinemical

x' = v cos(fai)
y' = v sin(fai)
(fai)' = v tan(delta)/L

x~ = x - xr;
y~ = y - yr;
(fai)~ = (fai) - (fai)r
(delta)~ = delta - (delta)r;
v~ = v - vr.


X = [x~ y~ (fai)~];
U = [(delta)~ v~];


     [0  0  -v sin(fai)]
A  = [0  0   v cos(fai)]
     [0  0       0     ]

    [     0              cos(fai)   ]
B = [     0              sin(fai)   ]
    [v/L cos2(delta)   tan(delta)/L ]

###########################################*/

namespace controller {
namespace mpc_controller {

MpcController::MpcController() : pnh_("~") {
  matrix_state_ = Matrix::Zero(state_size_, 1);
  matrix_a_ = Matrix::Zero(state_size_, state_size_);
  matrix_ad_ = Matrix::Zero(state_size_, state_size_);
  matrix_b_ = Matrix::Zero(state_size_, control_size_);
  matrix_bd_ = Matrix::Zero(state_size_, control_size_);
  matrix_q_ = Matrix::Zero(state_size_, state_size_);
  matrix_r_ = Matrix::Zero(control_size_, control_size_);

  lower_bound_ = Matrix::Zero(control_size_, 1);
  upper_bound_ = Matrix::Zero(control_size_, 1);
  lower_state_bound_ = Matrix::Zero(state_size_, 1);
  upper_state_bound_ = Matrix::Zero(state_size_, 1);
  reference_state_ = Matrix::Zero(state_size_, 1);

  //配置动态更改参数服务
  cb = boost::bind(&MpcController::configCallback, this, _1, _2);
  dr_srv.setCallback(cb);

  pnh_.param("filter_param_", filter_param_, 0.6);
  pnh_.param("wheelbase_", wheelbase_, 1.5);

  pnh_.param("max_delta_steering_degree", max_delta_steering_degree_, 10.0);
  pnh_.param("max_steering_degree", max_steering_degree_, 430.0);
  pnh_.param("max_wheel_degree", max_wheel_degree_, 30.0);
  pnh_.param("uturn_max_steering_degree", uturn_max_steering_degree_, 445.0);
  pnh_.param("k_wheel2steering", k_wheel2steering_, 15.58);

  pnh_.param<double>("mpc_controller/weight_of_x", matrix_q_(0, 0), 1.0);
  pnh_.param<double>("mpc_controller/weight_of_y", matrix_q_(1, 1), 1.0);
  pnh_.param<double>("mpc_controller/weight_of_yaw", matrix_q_(2, 2), 100.0);
  pnh_.param<double>("mpc_controller/weight_of_steer", matrix_r_(0, 0), 0.0);
  pnh_.param<double>("mpc_controller/weight_of_speed", matrix_r_(1, 1), 0.0);

  pnh_.param<double>("mpc_controller/upper_state_x", upper_state_bound_(0, 0),
                     0.2);
  pnh_.param<double>("mpc_controller/upper_state_y", upper_state_bound_(1, 0),
                     0.2);
  pnh_.param<double>("mpc_controller/upper_state_yaw", upper_state_bound_(2, 0),
                     0.05);
  pnh_.param<double>("mpc_controller/upper_control_steer", upper_bound_(0, 0),
                     0.491);
  pnh_.param<double>("mpc_controller/upper_control_speed", upper_bound_(1, 0),
                     0.5);

  pnh_.param<double>("mpc_controller/lower_state_x", lower_state_bound_(0, 0),
                     -0.2);
  pnh_.param<double>("mpc_controller/lower_state_y", lower_state_bound_(1, 0),
                     -0.2);
  pnh_.param<double>("mpc_controller/lower_state_yaw", lower_state_bound_(2, 0),
                     -0.2);
  pnh_.param<double>("mpc_controller/lower_control_steer", lower_bound_(0, 0),
                     -0.491);
  pnh_.param<double>("mpc_controller/lower_control_speed", lower_bound_(1, 0),
                     -0.5);

  sub_localization_ =
      pnh_.subscribe("/localization/estimation", 1,
                     &MpcController::LocalizationCallback, this);
  sub_localtraj_ = pnh_.subscribe("/local_trajectory", 1,
                                  &MpcController::TrajectoryCallback, this);
  sub_steerfeedback_ = pnh_.subscribe("/rock_can/steer_feedback", 1,
                                      &MpcController::SteerCallback, this);
  sub_stager_mode_ = pnh_.subscribe("/stager_mode", 5,
                                    &MpcController::stagerModeCallback, this);
  pub_steer_cmd_ =
      pnh_.advertise<cyber_msgs::steercmd>("/rock_can/steer_command", 10);

  ros::MultiThreadedSpinner spinner(4);
  spinner.spin();
}

MpcController::~MpcController() {}

void MpcController::stagerModeCallback(const std_msgs::Int8 mode_in) {
  stager_mode_ = mode_in.data;
}

void MpcController::TrajectoryCallback(
    const cyber_msgs::LocalTrajList::ConstPtr &traj_ptr) {
  if (traj_ptr->points.size() == 0) return;
  target_trajectory_.clear();
  geometry_msgs::Pose target_point_;

  for (auto iter = traj_ptr->points.begin(); iter != traj_ptr->points.end();
       iter++) {
    target_point_.position = iter->position;
    target_point_.orientation = iter->orientation;
    TrajPoint temp(target_point_, iter->mode);
    temp.heading = iter->theta;
    target_trajectory_.push_back(temp);
  }

  change_lane_point = -1;
  for (int i = 0; i < target_trajectory_.size() - 1; i++) {
    if (target_trajectory_[i].mode == 1 &&
        target_trajectory_[i + 1].mode ==
            9)  //寻找换道点,0000000001999999999992
    {
      change_lane_point = i;
      break;
    }
    // printf("%d",target_trajectory[i].mode);
  }

  current_point = 0;
  path_flag = true;
  target_flag = true;
  //赋值给全局保护变量
  Tmp_param tmp_localTrajectory;
  tmp_localTrajectory.tmp_change_lane_point = change_lane_point;
  tmp_localTrajectory.tmp_current_point = current_point;
  tmp_localTrajectory.tmp_target_trajectory = target_trajectory_;
  global_param_ = tmp_localTrajectory;
}

void MpcController::update_target_point() {
  geometry_msgs::Pose ego_pose = current_pose_.pose;
  double ego_yaw = tf::getYaw(ego_pose.orientation);
  Tmp_param tmp_poseCallback;
  tmp_poseCallback.tmp_current_point = global_param_.tmp_current_point;
  tmp_poseCallback.tmp_change_lane_point = global_param_.tmp_change_lane_point;
  tmp_poseCallback.tmp_target_trajectory = global_param_.tmp_target_trajectory;
  //计算当前位置对应点
  double temp_dis = sqrt(
      pow(current_pose_.pose.position.y -
              tmp_poseCallback
                  .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                  .point.position.y,
          2) +
      pow(current_pose_.pose.position.x -
              tmp_poseCallback
                  .tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
                  .point.position.x,
          2));
  for (int i = tmp_poseCallback.tmp_current_point + 1;
       i < tmp_poseCallback.tmp_target_trajectory.size(); i++) {
    double next_dis =
        sqrt(pow(current_pose_.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(current_pose_.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2));
    if (next_dis <= temp_dis) {
      tmp_poseCallback.tmp_current_point = i;
      temp_dis = next_dis;
    } else
      break;
  }

  int further_current_point =
      tmp_poseCallback
          .tmp_current_point;  //防止由于道路拼接导致的当前点搜索出现卡住（由于折返）
  for (int i = tmp_poseCallback.tmp_current_point + 1;
       i <= tmp_poseCallback.tmp_current_point + 20; i++) {
    if (i >= tmp_poseCallback.tmp_target_trajectory.size()) break;
    double next_dis =
        sqrt(pow(current_pose_.pose.position.y -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.y,
                 2) +
             pow(current_pose_.pose.position.x -
                     tmp_poseCallback.tmp_target_trajectory[i].point.position.x,
                 2));
    if (next_dis < temp_dis)  //使用小于可以防止通过同一个点
    {
      further_current_point = i;
      temp_dis = next_dis;
    }
  }
  if (further_current_point != tmp_poseCallback.tmp_current_point) {
    tmp_poseCallback.tmp_current_point = further_current_point;
    ROS_INFO("Use Further Current Point!");
  }
  target_pose_.pose =
      tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
          .point;
  target_pose_yaw_ =
      tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
          .heading;
}

void MpcController::update_matrix() {
  double v = current_vel_;
  double fai = current_yaw_;
  matrix_a_(0, 2) = -sin(fai) * v;
  matrix_a_(1, 2) = cos(fai) * v;
  matrix_a_(2, 2) = tan(current_wheel_rad_) / wheelbase_;
  Matrix matrix_i = Matrix::Identity(matrix_a_.cols(), matrix_a_.cols());
  matrix_ad_ = (matrix_i + ts_ * 0.5 * matrix_a_) *
               (matrix_i - ts_ * 0.5 * matrix_a_).inverse();

  matrix_b_(0, 1) = cos(fai);
  matrix_b_(1, 1) = sin(fai);
  matrix_b_(2, 0) = tan(current_wheel_rad_) / wheelbase_;
  matrix_b_(2, 1) =
      v / (wheelbase_ * cos(current_wheel_rad_) * cos(current_wheel_rad_));
  matrix_bd_ = ts_ * matrix_b_;
}

void MpcController::LocalizationCallback(
    const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in) {
  if (!path_flag || !target_flag || bparking_) return;
  // Tmp_param tmp_poseCallback;
  // tmp_poseCallback.tmp_current_point = global_param_.tmp_current_point;
  // tmp_poseCallback.tmp_change_lane_point = global_param_.tmp_change_lane_point;
  // tmp_poseCallback.tmp_target_trajectory = global_param_.tmp_target_trajectory;

  // localization_status_ = pose_in->status;
  current_pose_.pose = pose_in->pose;
  current_yaw_ = tf::getYaw(pose_in->pose.orientation);
  current_vel_ = pose_in->velocity.linear.x;
  current_ang_ = pose_in->velocity.angular.z;

  update_target_point();

  // update state
  double delta_x = current_pose_.pose.position.x - target_pose_.pose.position.x;
  double delta_y = current_pose_.pose.position.y - target_pose_.pose.position.y;
  // double L = sqrt(pow(delta_x, 2) + pow(delta_y, 2));
  double alpha = current_yaw_ - target_pose_yaw_;
  if (alpha < -M_PI) alpha += 2 * M_PI;
  if (alpha > M_PI) alpha -= 2 * M_PI;
  matrix_state_(0, 0) = delta_x;
  matrix_state_(1, 0) = delta_y;
  matrix_state_(2, 0) = alpha;

  // update state matrix and control matrix
  update_matrix();

  double wheel_rad = current_wheel_rad_;

  cyberc3::common::math::MpcOsqp mpc_osqp(
      matrix_ad_, matrix_bd_, matrix_q_, matrix_r_, matrix_state_, lower_bound_,
      upper_bound_, lower_state_bound_, upper_state_bound_, reference_state_,
      mpc_max_iter_, horizon_, mpc_eps_);
  if (!mpc_osqp.Solve(&control_cmd_)) {
    AERROR << "MPC OSQP solver failed";
  } else {
    AINFO << "MPC OSQP problem solved! ";
    wheel_rad = control_cmd_.at(0);
  }

  double wheel_degree = wheel_rad / 0.01745;
  if (wheel_degree > max_wheel_degree_) {
    wheel_degree = max_wheel_degree_;
  } else if (wheel_degree < -max_wheel_degree_) {
    wheel_degree = -max_wheel_degree_;
  }

  final_steering_degree_ = Wheel2Steering(wheel_degree);

  if (abs(final_steering_degree_ - former_steering_degree_) >
      max_delta_steering_degree_) {
    (final_steering_degree_ - former_steering_degree_ > 0)
        ? (final_steering_degree_ =
               former_steering_degree_ + max_delta_steering_degree_)
        : (final_steering_degree_ =
               former_steering_degree_ - max_delta_steering_degree_);
  }
  final_steering_degree_ = filter_param_ * final_steering_degree_ +
                           (1.0 - filter_param_) * former_steering_degree_;

  // if (tmp_poseCallback.tmp_change_lane_point != -1 ||
  //       tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
  //               .mode == 9 ||
  //       tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
  //               .mode == 1 ||
  //       tmp_poseCallback.tmp_target_trajectory[tmp_poseCallback.tmp_current_point]
  //               .mode ==
  //           2)
  //           //当检测到换道点的时候、或者在换道过程中，或者在发车中限制方向盘的转速
  //   {
  //     double max_delta_wheel_output = 0.7 * 0.01745;  //转换为弧度

  //     if (abs(final_steer_cmd - former_steer_cmd) > 0.01 * 0.01745) {
  //       (final_steer_cmd - former_steer_cmd > 0)
  //           ? (final_steer_cmd = former_steer_cmd + max_delta_wheel_output)
  //           : (final_steer_cmd =
  //                  former_steer_cmd -
  //                  max_delta_wheel_output);
  //                  //一秒钟方向盘转角最大为(max_delta_wheel_output
  //                                            //* 100)度
  //     }

  //     former_steer_cmd = final_steer_cmd;  //更新方向盘转角
  //   }

  if (stager_mode_ == 4) {
    if (final_steering_degree_ > uturn_max_steering_degree_)
      final_steering_degree_ = uturn_max_steering_degree_;
    else if (final_steering_degree_ < -uturn_max_steering_degree_)
      final_steering_degree_ = -uturn_max_steering_degree_;
  } else {
    if (final_steering_degree_ > max_steering_degree_)
      final_steering_degree_ = max_steering_degree_;
    else if (final_steering_degree_ < -max_steering_degree_)
      final_steering_degree_ = -max_steering_degree_;
  }

  former_steering_degree_ = final_steering_degree_;

  // update steer_cmd
  steer_cmd_.enable_auto_steer = true;
  steer_cmd_.is_updated = true;
  steer_cmd_.steer_cmd = final_steering_degree_;

  ROS_INFO(
      "MpcController:\ncurrent_vel_: %f\talpha: %f\t"
      "steering_output: %f\n stager_mode: %d\t",
      current_vel_, alpha, final_steering_degree_, stager_mode_);
  // ofstream fout;
  // fout.open("/path/to/workspace/wheeloutput.txt",ios::app);
  // if (current_steer_angle != 0)
  //    fout <<target_point<<"\t"<< L << "\t" <<alpha<<"\t"<< wheel_output.data
  //    <<"\t"<<target_pose_.pose.position.x<<"\t"<<target_pose_.pose.position.y<<"\t"<<current_pose_.pose.position.x<<"\t"<<current_pose_.pose.position.y<<"\t"<<reference_distance<<"\n";
  // fout.close();
  pub_steer_cmd_.publish(steer_cmd_);
}

void MpcController::configCallback(
    ::mpc_controller::mpc_controllerConfig &config, uint32_t level) {
  matrix_q_(0, 0) = config.weight_of_x;
  matrix_q_(1, 1) = config.weight_of_y;
  matrix_q_(2, 2) = config.weight_of_yaw;
  matrix_r_(0, 0) = config.weight_of_speed;
  matrix_r_(1, 1) = config.weight_of_steer;
  filter_param_ = config.filter_param;
  std::cout << "weight_of_x\t" << config.weight_of_x << std::endl;
  std::cout << "weight_of_y\t" << config.weight_of_y << std::endl;
  std::cout << "weight_of_yaw\t" << config.weight_of_yaw << std::endl;
  std::cout << "weight_of_speed\t" << config.weight_of_speed << std::endl;
  std::cout << "weight_of_steer\t" << config.weight_of_steer << std::endl;
  std::cout << "filter_param\t" << config.filter_param << std::endl;
}

double MpcController::Steering2Wheel(double steering_angle) {
  double wheel_angle;
  wheel_angle = -steering_angle / k_wheel2steering_;
  return wheel_angle;
}

double MpcController::Wheel2Steering(double wheel_angle) {
  double steering_angle;
  steering_angle = -wheel_angle * k_wheel2steering_;
  return steering_angle;
}

void MpcController::SteerCallback(
    const cyber_msgs::SteerFeedback::ConstPtr &msg) {
  double steer = msg->SteerAngle;
  current_wheel_degree_ = Steering2Wheel(steer);
  current_wheel_rad_ = current_wheel_degree_ * 0.01745;
}

}  // namespace mpc_controller
}  // namespace controller

int main(int argc, char **argv) {
  ros::init(argc, argv, "mpc_controller");

  controller::mpc_controller::MpcController mpc_controller;

  return 0;
}
