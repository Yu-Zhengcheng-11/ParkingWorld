cmake_minimum_required(VERSION 2.8.3)
project(lqr_kinematic)

add_compile_options(-std=c++14)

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


catkin_package(

)

include_directories(
  ${CMAKE_SOURCE_DIR}
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  src
)

add_executable(${PROJECT_NAME}_node  lqr_kinematic.cpp linear_quadratic_regulator.cc)

target_link_libraries(${PROJECT_NAME}_node ${catkin_LIBRARIES} lqr glog)
add_dependencies(${PROJECT_NAME}_node  ${catkin_EXPORTED_TARGETS})
