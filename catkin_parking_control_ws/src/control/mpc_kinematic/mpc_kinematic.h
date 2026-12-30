#pragma once

#include <ros/ros.h>
#include <std_msgs/Float32.h>
#include <std_msgs/Int8.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <iostream>
#include <string>
#include <vector>

#include "common/log.h"
#include "common/math/mpc_osqp.h"
#include "common/math/filters/digital_filter.h"
#include "common/math/filters/digital_filter_coefficients.h"
#include "cyber_msgs/LocalTrajList.h"
#include "cyber_msgs/LocalTrajPoint.h"
#include "cyber_msgs/LocalizationEstimate.h"
#include "cyber_msgs/SpeedFeedback.h"
#include "cyber_msgs/SteerFeedback.h"
#include "cyber_msgs/steercmd.h"
#include "tf/transform_datatypes.h"

namespace controller {
namespace MPC_kinematic {
using namespace std;
using Matrix = Eigen::MatrixXd;
class MPC_kinematic {
    public:
    MPC_kinematic();
    ~MPC_kinematic();

    private:
    struct Pose {
        double x;
        double y;
        double yaw;
        double linear_v;
        double angular_v;
        double kappa;
    };
    ros::NodeHandle pnh_;
    ros::Subscriber sub_localization_;
    ros::Subscriber sub_localtraj_;
    ros::Subscriber sub_steerfeedback_;
    ros::Subscriber sub_stager_mode_;
    ros::Subscriber sub_speedfeedback_;
    ros::Publisher pub_steer_cmd_;

    cyber_msgs::LocalTrajList target_traj_;
    cyber_msgs::LocalizationEstimate localization_;
    cyber_msgs::steercmd steer_cmd_;
    int8_t gear_;
    Pose current_pose_;
    Pose target_pose_;

    double current_wheel_degree_;
    double current_wheel_rad_ = 0.0;
    double former_wheel_rad_ = 0.0;
    double Ts_ = 0.05;

    double wheel_degree_feedback_;
    double wheel_rad_feedback_;
    double wheelbase_;
    double filter_param_;
    double k_wheel2steering_;
    double max_delta_steering_degree_;
    double max_steering_degree_;
    double max_wheel_degree_;
    double wheel_zero_;
    double look_forward_dis_;
    double mpc_eps_;
    int max_iter_;

    double final_steering_degree_;
    double former_steering_degree_ = 0.0;
    bool traj_updated_ = false;

    const int state_size_ = 3;
    const int control_size_ = 2;
    const int horizon_ = 30;
    Matrix matrix_state_;
    Matrix matrix_a_;
    Matrix matrix_ad_;
    Matrix matrix_b_;
    Matrix matrix_bd_;
    Matrix matrix_q_;
    Matrix matrix_r_;

    Matrix lower_control_bound_;
    Matrix upper_control_bound_;
    Matrix lower_state_bound_;
    Matrix upper_state_bound_;
    Matrix reference_state_;

    //数字滤波器
    cyberc3::common::math::DigitalFilter digital_filter_;


    std::vector<double> control_cmd_ = {0.0, 0.0};


    void TrajectoryCallback(const cyber_msgs::LocalTrajList::ConstPtr &traj_ptr);

    void LocalizationCallback(
        const cyber_msgs::LocalizationEstimate::ConstPtr &pose_in);

    void SteerCallback(const cyber_msgs::SteerFeedback::ConstPtr &msg);

    void SpeedCallback(const cyber_msgs::SpeedFeedback::ConstPtr &msg);

    void StagerModeCallback(const std_msgs::Int8 mode_in);

    double Steering2Wheel(double steering_angle);

    double Wheel2Steering(double wheel_angle);

    void compute_control_command();

    cyber_msgs::LocalTrajPoint QueryNearestPointByPosition(
        const double x, const double y, const double distance);
    
    double PointDistanceSquare(const cyber_msgs::LocalTrajPoint &point,
                                const double x, const double y);
};

}
}