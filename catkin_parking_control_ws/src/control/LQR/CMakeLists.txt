cmake_minimum_required(VERSION 2.8.3)
project(lqr)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  dynamic_reconfigure
  cyber_msgs
  geometry_msgs
  roscpp
  sensor_msgs
  rospy
  std_msgs
  tf
  visualization_msgs
  message_generation
)

find_package(Eigen3 REQUIRED)
find_package(glog REQUIRED NO_MODULE)
find_package(absl REQUIRED NO_MODULE)

generate_dynamic_reconfigure_options(
  cfg/LQR.cfg
)


catkin_package(

)

include_directories(
  ${CMAKE_SOURCE_DIR}
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

set (SRCS ../../common/math/filters/digital_filter_coefficients.cc
          ../../common/math/filters/digital_filter.cc
)

add_executable(${PROJECT_NAME}_node  ${SRCS} LQR.cpp leadlag_controller.cc)

target_link_libraries(${PROJECT_NAME}_node ${catkin_LIBRARIES} math_utils linear_interpolation lqr glog vec2d absl::strings)
#add_dependencies(${PROJECT_NAME}_node  ${PROJECT_NAME}_gencfg ${catkin_EXPORTED_TARGETS})
