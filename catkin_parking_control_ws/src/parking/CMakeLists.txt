cmake_minimum_required(VERSION 3.5)
project(parking)

add_compile_options(-std=c++17)


find_package(catkin REQUIRED COMPONENTS
	roscpp
	std_msgs
	cyber_msgs
	sensor_msgs
	message_generation
	dynamic_reconfigure
)

generate_dynamic_reconfigure_options(
  cfg/control_param.cfg
)

find_package(absl REQUIRED NO_MODULE)
find_package(Eigen3 REQUIRED)
find_package(gflags REQUIRED NO_MODULE)
find_package(glog REQUIRED NO_MODULE)
find_package(osqp REQUIRED NO_MODULE)
include_directories(
  ${CMAKE_SOURCE_DIR}
  ${catkin_INCLUDE_DIRS}
	${EIGEN3_INCLUDE_DIR}
	../common/utils/
	../common/math/
)

catkin_package()

add_executable(parking_control
	control/control.cc
	control/controller/pure_pursuit.cc
	control/controller/rear_feedback.cc
	control/controller/parking_lqr.cc
	../common/math/linear_quadratic_regulator.cc)
add_dependencies(parking_control ${catkin_EXPORTED_TARGETS})
target_link_libraries(parking_control
	${catkin_LIBRARIES}
	glog::glog
	vec2d
	math_utils
	linear_interpolation)

catkin_install_python(PROGRAMS
	scripts/publish_fake_traj.py
	scripts/parking_closed_loop_sim.py
	scripts/parking_rviz_speed_marker.py
	scripts/parking_nmpc_control.py
	DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(FILES launch/parking_closed_loop_viz.launch
	DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch)
install(FILES rviz/parking_closed_loop.rviz
	DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/rviz)
