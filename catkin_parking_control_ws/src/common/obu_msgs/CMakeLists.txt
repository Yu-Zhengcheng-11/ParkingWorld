cmake_minimum_required(VERSION 2.8.3)
project(obu_msgs)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  message_generation
  roscpp
  sensor_msgs
  std_msgs
)

## Generate messages in the 'msg' folder
add_message_files(
  FILES
  ActiveSafetyInformation.msg
  ActiveSafetyInformationMore.msg
  LaneExtendLane.msg
  LaneExtendsMovements.msg
  LaneExtendsPoints.msg
  LinkExtendLink.msg
  LinkExtendsMovements.msg
  LinkExtendsPoints.msg
  LinkExtendsSpeedLimits.msg
  LogicalMapInformation.msg
  MapProcessing.msg
  MapProcessingMore.msg
  MotorVehicleMore.msg
  NodeExtendNode.msg
  ObuInformation.msg
  ObuInformationMore.msg
  PTC.msg
  RoadsideInformation.msg
  Rsi.msg
  RsiContent.msg
  RsiInformation.msg
  RsiPoint.msg
  RsuInformation.msg
  RsuInformationMore.msg
  SignalLight.msg
  SignalLightInformation.msg
  SignalLightPhase.msg
  SignalLightStatus.msg
  SignalResults.msg
  SignalResultsInformation.msg
)

## Generate added messages and services with any dependencies listed here
generate_messages(
  DEPENDENCIES
  geometry_msgs
  sensor_msgs
  std_msgs
)

## The catkin_package macro generates cmake config files for your package
catkin_package(
  CATKIN_DEPENDS message_runtime geometry_msgs roscpp sensor_msgs std_msgs
)
