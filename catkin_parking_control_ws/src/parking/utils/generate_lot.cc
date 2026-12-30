/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file generate_lot.cc
 * @author Chun Lin 
 * @brief 单次运行，基于自身位置生成停车点坐标
 * @version IVFC20
 * @date 2020-11-17
 *
 * @maintainer
 */

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <ros/ros.h>
#include <tf/transform_datatypes.h>

#include <fstream>
#include <limits>
#include <list>

#include "common/math/pose2d.h"
#include "cyber_msgs/LocalizationEstimate.h"

using cyberc3::common::math::Pose2d;

std::list<Pose2d> pose;
double callback_time;
bool callback = false;
bool down = false;

void WriteFile(const double x, const double y, const double theta) {
  std::ofstream ofile;
  ofile.open("CSTEST_test_lots1.txt", std::ios_base::app);
  ofile << std::setiosflags(std::ios::fixed) << std::setprecision(14);
  ofile << x << " " << y << " " << theta << "\n";
  ofile.close();
}

void PoseCallback(const cyber_msgs::LocalizationEstimateConstPtr& pose_in) {
  if (!callback){ 
     callback_time = static_cast<double>(absl::ToUnixNanos(absl::Now())) / 1e9;
  callback = true;
} 
  // std::cout << "a" << std::endl;
  pose.emplace_back(pose_in->pose.position.x, pose_in->pose.position.y,
                    tf::getYaw(pose_in->pose.orientation));

}

bool isbad(double x, double y, double theta) {
  bool bad = false;
  for (std::list<Pose2d>::iterator citer = pose.begin(); citer != pose.end();) {
    if (std::fabs(citer->x() - x) > 0.005 ||
        std::fabs(citer->y() - y) > 0.005 ||
        std::fabs(citer->theta() - theta) > 0.005) {
      bad = true;
      pose.erase(citer++);
    } else {
      ++citer;
    }
  }
  return bad;
}

void TimerCallback(const ros::TimerEvent& event) {
  
  if ((!callback) || down) return;
  // std::cout << "b" << std::endl;
  const double time = static_cast<double>(absl::ToUnixNanos(absl::Now())) / 1e9;
  // std::cout << callback_time << std::endl;
  if (time < callback_time + 2.0) return;
  
  printf("pose number: %zd\n", pose.size());

  double mean_x = 0.0;
  double mean_y = 0.0;
  double mean_theta = 0.0;
  for (std::list<Pose2d>::const_iterator citer = pose.begin();
       citer != pose.end(); ++citer) {
    mean_x += citer->x();
    mean_y += citer->y();
    mean_theta += citer->theta();
  }

  mean_x /= pose.size();
  mean_y /= pose.size();
  mean_theta /= pose.size();

  while (isbad(mean_x, mean_y, mean_theta)) {
    mean_x = 0.0;
    mean_y = 0.0;
    mean_theta = 0.0;
    for (std::list<Pose2d>::const_iterator citer = pose.begin();
         citer != pose.end(); ++citer) {
      mean_x += citer->x();
      mean_y += citer->y();
      mean_theta += citer->theta();
    }

    mean_x /= pose.size();
    mean_y /= pose.size();
    mean_theta /= pose.size();
  }

  printf("Then pose number: %zd\n", pose.size());

  WriteFile(mean_x, mean_y, mean_theta);
  printf("x:%lf, y:%lf, theta:%lf\n", mean_x, mean_y, mean_theta);
  down = true;
}

int main(int argc, char** argv) {
  ros::init(argc, argv, "path_record");
  printf("waiting for topic:/localization/estimation\n");

  ros::NodeHandle nh("~");
  ros::Subscriber sub_pose_ =
      nh.subscribe("/localization/estimation", 1, &PoseCallback);

  ros::Timer timer_ = nh.createTimer(ros::Duration(0.1), &TimerCallback);

  ros::spin();
  return 0;
}
