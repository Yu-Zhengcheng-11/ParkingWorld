# ParkingE2E_Reinforcement Learning

## Setup
1. Install ROS
2. Install conda
3. Build the environment
```Shell
conda env create -f environment.yml # or "environment_dk.yml" 这个环境是Gaussian_DK专用
conda activate REAP # or ParkingE2E_DK
GS_PROJECT_PATH=${GS_PROJECT_PATH} # 等号后面是GS项目的路径，路径最后不要有“/”  如果是ParkingE2E, 请到gaussian_splatting项目下；如果是ParkingE2E_DK, 请到Gaussian_DK项目下
pip install ${GS_PROJECT_PATH}/submodules/diff-gaussian-rasterization
pip install ${GS_PROJECT_PATH}/submodules/simple-knn
pip install ${GS_PROJECT_PATH}/submodules/fused-ssim

cd ext
pip install -e .

```
### 下面是ROS相关内容，当前版本只在rviz可视化界面中需要ROS，请根据需要进行安装
如果安装了rospy报错，先安装rospy:
> sudo apt-get install python3-rospy

如果安装完还报错，则需要添加一下编译器(比如pycharm)中ros环境的配置，如下图：
![img.png](./resource/pycharm_debug1.png)

并添加一下ros的环境变量:
> PYTHONUNBUFFERED=1;ROS_DISTRO=noetic;ROS_PACKAGE_PATH=/opt/ros/noetic/share;LD_LIBRARY_PATH=/opt/ros/noetic/lib:$LD_LIBRARY_PATH;PATH=/opt/ros/noetic:${PATH}

如下图：
![img.png](resource/pycharm_debug2.png)


## Usage
### 数据制作
可用于训练的场景最小单元如下：

![img.png](resource/dataset_1.png)

其中，`grid_map`文件夹中至少包含如下几项：

![img.png](resource/dataset_2.png)

`ret_3dgs`中则是3DGS重建的场景：

![img.png](resource/dataset_3.png)

### Metaconfig
在运行之前需要将metaconfig_template.py复制一份并更名为meta_config.py，其中包括
>GAUSSIAN_PROJECT_DIR #3dgs项目路径 \
>PARENT_PROJECT_DIR #本项目父文件夹路径，便于读取scene中数据\
> REPLAY_MEMORY_PATH #replay buffer路径，建议放在内存容量较高的地方

### Config
config.py中包含了需要调整的参数参数信息和场景列表(SCENE_NAME_LIST),场景名称和scene文件夹下一致


### Train
```Shell
cd REAP/src
python ./train/train.py
```

如果训练过程占用CPU资源过大，可以在特定核心上进行训练（其中0-3表示使用0-3这几个核心）：
> taskset -c 0-3 python ./train/train_HOPE_sac.py

其他注意事项：
如何将原版GS切换为Gaussian_DK:
> 1. 采用`environment_dk.yml`而不是`environment.yml`
> 2. 在Gaussian_DK中安装diff和simple_knn而不是在gaussian_splatting中安装（应该采用ParkingE2E_DK环境而不是ParkingE2E环境）
> 3. 请将`resource/cameras.py`文件替换掉`Gaussian-DK/scene/cameras.py`文件！
> 4. 修改`HOPE_GS`和`rosbag2colmap_interface`两个项目中的`GAUSSIAN_PROJECT_DIR`

Gaussian_DK中的参数说明：
```python
#DK_3dgs embedded
exposure_time = 0.625  #等效为相机的曝光时间，越大画面越亮
ISO = 1.6              #等效为相机ISO，越大画面越亮，和曝光时间组合使用保证不过曝
f_number = 3       #等效为相机光圈大小，越大画面越暗，尽量不要调整，动一点点对亮度影响很大
render_lightup = True  #正常就保持开启，如果觉得拖慢了训练速度可以关掉，但是就无法使用lightup模式和hdr模式
render_hdr = True
render_mode = 'render' #render模式渲染原图，lightup模式渲染提亮后的图，hdr模式渲染hdr图

```


如何切换四相机和六相机：

> 修改`HOPE_GS`和`rosbag2colmap_interface`两个项目中的`CAMERA_LIST`






### Evaluate
```Shell
cd src
python ./train/evaluate.py
```


---

如果出现错误：
> This application failed to start because no Qt platform plugin could be initialized. Reinstalling the application may fix this problem.

则导入下面的内容：
> export QT_QPA_PLATFORM=offscreen