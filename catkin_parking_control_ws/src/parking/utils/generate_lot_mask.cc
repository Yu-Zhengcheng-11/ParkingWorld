/**
 * Copyright (c) 2020 CyberC3 Authors. All Rights Reserved.
 *
 * @file generate_lot_mask.cc
 * @author Chun Lin 
 * @brief
 * @version IVFC20
 * @date 2020-11-18
 *
 * @maintainer
 */

#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <list>

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <ros/ros.h>
#include <tf/transform_datatypes.h>

#include "common/math/box2d.h"
#include "common/math/pose2d.h"
#include "common/params/vehicle_param.h"
#include "hdmap/src/Impl.h"
#include "opencv2/opencv.hpp"
#include "parking/planning/hdmap_manager.h"

using cyberc3::common::math::Box2d;
using cyberc3::common::math::Pose2d;

constexpr double kOriginXUnder = -205.0;
constexpr double kOriginYUnder = 1455.0;

constexpr double kOriginXA = -250.58093759638723;
constexpr double kOriginYA = 1569.2727591483854;

constexpr double kOriginXB = -178.78001033689361;
constexpr double kOriginYB = 1460.413439839147;

constexpr double kOriginXC = -210.35323708521901;
constexpr double kOriginYC = 1513.093068162445;

constexpr double kOriginXD = 392.62594910204643;
constexpr double kOriginYD = 1000.6434810399078;

constexpr double kOriginXE = 816.0946405675495;
constexpr double kOriginYE = 1232.3149284692481;

constexpr double kOriginXF = 1104.7147332831519;
constexpr double kOriginYF = 916.6261400077492;

constexpr double kOriginXSJTU1 = 1556.0;
constexpr double kOriginYSJTU1 = 1316.0;

constexpr double kOriginXSJTU2 = 1710.0;
constexpr double kOriginYSJTU2 = 1060.0;

constexpr double kOriginXCSTEST = 985.0;
constexpr double kOriginYCSTEST = 1035.0;

struct Lot {
  Pose2d lot_pose;
  std::size_t nid;
  std::size_t nearest_index;
  bool boccupied = false;
  unsigned char occupy_count = 0;
  Lot(double x, double y, double theta, std::size_t id, std::size_t index)
      : lot_pose(x, y, theta),
        nid(id),
        nearest_index(index),
        boccupied(false),
        occupy_count(0) {}
};

void Two2OneImg(const cv::Mat &src1, const cv::Mat &src2, cv::Mat *dst) {
  int row = src1.rows;
  int col = src1.cols;
  if (row != src2.rows || col != src2.cols) std::cout << "row or col error!";
  *dst = cv::Mat::zeros(row, col, CV_8UC1);

#pragma omp parallel for
  for (int r = 0; r < row; ++r) {
    const uchar *itsrc1 = src1.ptr<uchar>(r);
    const uchar *itsrc2 = src2.ptr<uchar>(r);
    uchar *itdst = dst->ptr<uchar>(r);
    for (int c = 0; c < col; ++c, ++itsrc1, ++itsrc2, ++itdst) {
      *itdst = (*itsrc1 || *itsrc2) ? 255 : 0;
    }
  }
}

void GenerateMask(const std::string &lots_path, const std::string &map_path,
                  double origin_x_, double origin_y_, double length,
                  double width, double xy_grid_resolution_) {
  cv::Mat global_map_ = cv::imread(map_path, cv::IMREAD_GRAYSCALE);
  cv::Mat lots_mask_ =
      cv::Mat::zeros(global_map_.rows, global_map_.cols, CV_8UC1);
  std::list<Lot> lots_;
  std::ifstream fin;
  std::string str;
  std::stringstream ss;

  fin.open(lots_path, std::ios_base::in);
  if (!fin.is_open()) {
    std::cout << "Couldn't open this file!";
    return;
  }
  while (getline(fin, str)) {
    if (str.length() > 1) {
      ss.str("");
      ss.clear();
      ss << str;

      std::size_t id, index;
      double x, y, theta;

      ss >> id >> x >> y >> theta >> index;

      lots_.emplace_back(x, y, theta, id, index);
    }
  }

  fin.close();

  if (lots_.empty()) std::cout << "Initialize lotslist error!";
  double shift_distance =
      vehicle_param::kLength / 2 - vehicle_param::kRearToBack;

  for (int i = 0; i < lots_mask_.rows; ++i) {
    uchar *p = lots_mask_.ptr<uchar>(i);
    for (int j = 0; j < lots_mask_.cols; ++j) {
      for (std::list<Lot>::const_iterator iter = lots_.begin();
           iter != lots_.end(); ++iter) {
        Box2d temp_box({iter->lot_pose.x() - origin_x_ +
                            std::cos(iter->lot_pose.theta()) * shift_distance,
                        iter->lot_pose.y() - origin_y_ +
                            std::sin(iter->lot_pose.theta()) * shift_distance},
                       iter->lot_pose.theta(), length, width);

        if (temp_box.IsPointIn(
                {(j + 0.5) * xy_grid_resolution_,
                 (lots_mask_.rows - i + 0.5) * xy_grid_resolution_}))
          (*(p + j)) = iter->nid;
      }
    }
  }
  cv::Mat lot_mask;
  Two2OneImg(lots_mask_, global_map_, &lot_mask);

  cv::imwrite("CSTEST_lots_test.png", lots_mask_);
  cv::imshow("lot_mask", lot_mask);
  cv::waitKey(0);
}

/**
 * @brief 通过高精地图生成一定范围的停车场mask
 *
 * @param hdmap_manager 高精地图管理器
 * @param map_path 场地PNG图像文件的路径
 * @param point 目标点
 * @param distance 给定的查询距离
 * @return void
 */
void GenerateMaskByHDMap(cyberc3::planning::HDMapManager &hdmap_manager,
                         const std::string &map_path, common::PointENU point,
                         double distance) {
  // 一些生成mask用的参数，感觉一般没有修改的需求，就不放进函数的传参了。
  double origin_x = *point.x;
  double origin_y = *point.y;
  double length = 4.5;
  double width = 2.0;
  double xy_grid_resolution = 0.1;

  // 全局的图像
  cv::Mat global_map_ = cv::imread(map_path, cv::IMREAD_GRAYSCALE);
  // 停车位mask
  cv::Mat lots_mask_ =
      cv::Mat::zeros(global_map_.rows, global_map_.cols, CV_8UC1);
  // 存放停车位信息的列表
  std::list<Lot> lots_;
  // 停车位指针vector
  std::vector<ParkingSpaceInfoConstPtr> nearby_parking_spaces;
  // 从高精度地图管理器中获取停车位指针vector
  hdmap_manager.GetMap()->GetParkingSpaces(point, distance,
                                           &nearby_parking_spaces);
  // 遍历停车位指针vector，将所需停车位的x,y,heading,id,index放入lots
  // index 和 id 的对应关系保存在文件
  std::ofstream ofs_id_to_index("cs_unturn_lots_id_to_index.txt");
  int index = 127;
  for (const auto &parking_space_info : nearby_parking_spaces) {
    common::math::Polygon2d parking_space_outline =
        parking_space_info->outline();
    common::math::Box2d parking_space_bbox =
        parking_space_outline.BoundingBoxWithHeading(
            parking_space_info->heading());
    common::math::Vec2d parking_space_center = parking_space_bbox.center();
    lots_.emplace_back(parking_space_center.x(), parking_space_center.y(),
                       parking_space_info->heading(),
                       std::stol(parking_space_info->id()), index);
    std::cout << "lots" << parking_space_info->id() << " "
              << parking_space_center.x() << " " << parking_space_center.y()
              << " " << parking_space_info->heading() << std::endl;
    index++;

    ofs_id_to_index << parking_space_info->id() << " " << index << std::endl;
    if (index > 255) {
      throw std::runtime_error(
          "too many slots! slot number cannot larger than 128.");
    }
  }
  ofs_id_to_index.close();
  // 本着最少修改原则，下面的内容copy原先函数GenerateMask里的实现
  if (lots_.empty()) std::cout << "Initialize lotslist error!";
  double shift_distance =
      vehicle_param::kLength / 2 - vehicle_param::kRearToBack;

  for (int i = 0; i < lots_mask_.rows; ++i) {
    uchar *p = lots_mask_.ptr<uchar>(i);
    for (int j = 0; j < lots_mask_.cols; ++j) {
      for (std::list<Lot>::const_iterator iter = lots_.begin();
           iter != lots_.end(); ++iter) {
        Box2d temp_box({iter->lot_pose.x() - origin_x +
                            std::cos(iter->lot_pose.theta()) * shift_distance,
                        iter->lot_pose.y() - origin_y +
                            std::sin(iter->lot_pose.theta()) * shift_distance},
                       iter->lot_pose.theta(), length, width);

        if (temp_box.IsPointIn(
                {(j + 0.5) * xy_grid_resolution,
                 (lots_mask_.rows - i + 0.5) * xy_grid_resolution}))
          (*(p + j)) = iter->nearest_index;
      }
    }
  }
  cv::Mat lot_mask;
  Two2OneImg(lots_mask_, global_map_, &lot_mask);
  cv::imwrite("cs_unturn_test_lots.png", lots_mask_);
  cv::imshow("lot_mask", lot_mask);
  cv::waitKey(0);
}

int main(int argc, char **argv) {
  // hdmap_manger需要ros句柄初始化
  ros::init(argc, argv, "generate_lot_mask");
  ros::NodeHandle nh("~");
  // 直接在代码中写入xml高精度图文件存放地址，此节点应该是单独使用的，所以影响不大，后续有需求再修改
  std::string hdmap_file_path =
      "src/hdmap/data/IVFC2021/changshu_23_11_18_no_line_change.xml";
  nh.setParam("hdmap_path", hdmap_file_path);
  // 初始化hdmap_manager
  cyberc3::planning::HDMapManager hdmap_manager(nh);

  std::cout << "ready to generate..." << std::endl;

  // 月牙弯
  // common::PointENU temp_point_;
  // temp_point_.x = 1625;
  // temp_point_.y = 1350;
  // temp_point_.z = 0;
  // GenerateMaskByHDMap(hdmap_manager,
  //                     "/path/to/workspace/src/parking/data/SJTU_yueyawan.png",
  //                     temp_point_, 50);

  // 常熟parking
  // common::PointENU temp_point_;
  // temp_point_.x = 64.0;
  // temp_point_.y = -110.0;
  // temp_point_.z = 0;
  // GenerateMaskByHDMap(
  //     hdmap_manager,
  //     "/path/to/workspace/src/parking/data/cs_park2.png",
  //     temp_point_, 30);

  // uturn test
  common::PointENU temp_point_;
  temp_point_.x = 68;
  temp_point_.y = -350;
  temp_point_.z = 0;
  GenerateMaskByHDMap(
      hdmap_manager,
      "/path/to/workspace/src/parking/data/uturn_test.png", temp_point_,
      200);

  // GenerateMask("/path/to/workspace/src/parking/data/SJTU2_lots.txt",
  //              "/path/to/workspace/src/parking/data/SJTU2.png",
  //              kOriginXSJTU2, kOriginYSJTU2, 4.5, 2.0, 0.1);  // C;

  return 0;
}
