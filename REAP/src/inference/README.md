## Setup
1. Install ROS
2. Install conda
3. Build the environment
```Shell
conda env create -f environment.yml # environment.yml在HOPE_GS根目录下
conda activate ParkingE2E # or ParkingE2E_DK
```

## Start Localization
```shell
roslaunch run_node run_hesai.launch
rosbag play *.bag

```


## Start Node
```Shell
roscore
python3 fisheye_undistort_node.py
python3 global_bev2bev.py

```