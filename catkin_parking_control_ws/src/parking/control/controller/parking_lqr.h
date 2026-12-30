#include <ros/ros.h>
#include "Eigen/Core"

#include "common/log.h"
#include "common/math/linear_quadratic_regulator.h"


namespace cyberc3 {
namespace control {
using namespace std;
using Matrix = Eigen::MatrixXd;
class LinearQuadratic {
public:
  explicit LinearQuadratic(const ros::NodeHandle& nh);
  virtual ~LinearQuadratic() = default;

  void LoadParams();
  void InitMatrix();
  void UpdateMatrix(const double target_speed);

  /**
   * @brief Compute steer
   *
   * @param distance_error positive when current position is on the left of
   * target pose
   * @param angle_error target theta to current vehicle theta, positive if
   * counter clockwise
   * @param kappa
   * @param target_speed
   * @return double
   */
  double ComputeSteer(double distance_error,
                      double angle_error,
                      double kappa,
                      double target_speed);
  double ComputeFeedForward(double ref_curvature, double current_speed_mps) const;

 private:
  struct Model_configs {
    double ts;
    double cf;
    double cr;
    double mass_fl;
    double mass_fr;
    double mass_rl;
    double mass_rr;
    double eps;
    double max_iteration;
  };
  double mass_ = 0.0;
  double lf_ = 0.0;
  double lr_ = 0.0;
  double iz_ = 0.0;
  
  Model_configs model_configs_;
  double wheelbase_;
  
  const int state_size_ = 4;
  Matrix matrix_state_;
  Matrix matrix_a_;
  Matrix matrix_ad_;
  Matrix matrix_a_coeff_;
  Matrix matrix_b_;
  Matrix matrix_bd_;
  Matrix matrix_q_;
  Matrix matrix_reverse_q_;  //倒档情况下的q矩阵
  Matrix matrix_r_;
  Matrix matrix_k_;

  double lateral_error_;
  double lateral_error_rate_;
  double heading_error_;
  double heading_error_rate_;
  double lateral_error_feedback_;
  double heading_error_feedback_;
  double ref_heading_;
  // double ref_heading_rate_;
  // double heading_rate_;
  double ref_curvature_;

  // added
  bool is_reverse_ = false;

  // -----old------
  double last_distance_error_;
  double last_angle_error_;
};
} // namespace control
} // namespace cyberc3