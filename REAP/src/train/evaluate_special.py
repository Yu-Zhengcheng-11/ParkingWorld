import sys

sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent

from src.train.scheduler import E2EModelManager, EpisodeManagerSingleThread

from src.interface.data_interface import DataInterface
from src.env.env import Environment



from src.config.configs import TrainConfig

import copy

import matplotlib.pyplot as plt
import numpy as np

import cv2

import rospy
import sys

from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from std_msgs.msg import Header
import tf
from tf.transformations import quaternion_from_euler
import numpy as np
from scipy.spatial.transform import Rotation as R

import numpy as np
from scipy.spatial.transform import Rotation as R


def transform_path_2d_with_yaw(T: np.ndarray, path_local: list):
    """
    Transform a 2D path [x, y, yaw] using a 4x4 homogeneous transformation matrix.

    :param T: 4x4 homogeneous transformation matrix (numpy array)
              Transforms from local -> world
    :param path_local: List of [x, y, yaw] in LOCAL frame (yaw in radians)
    :return: List of [x_world, y_world, yaw_world] (all in world frame)
    """
    transformed_path = []

    # Extract 3x3 rotation matrix from T
    R_world_from_local = T[:3, :3]  # Rotation component

    for point in path_local:
        x_local, y_local, yaw_local = point

        # === Transform position ===
        p_local = np.array([x_local, y_local, 0.0, 1.0])  # Homogeneous
        p_world = T @ p_local
        x_world, y_world, z_world = p_world[:3]

        # === Transform yaw: rotate the direction vector ===
        # Represent local yaw as a 3D direction vector in X-Y plane
        dir_local = np.array([
            np.cos(yaw_local),
            np.sin(yaw_local),
            0.0
        ])  # Unit vector in direction of yaw_local

        # Rotate this vector using the rotation matrix
        dir_world = R_world_from_local @ dir_local
        dir_world = dir_world[:2]  # Take x, y components

        # Compute yaw in world frame from rotated direction
        yaw_world = np.arctan2(dir_world[1], dir_world[0])  # atan2(dy, dx)

        transformed_path.append([x_world, y_world, yaw_world])

    return transformed_path

def publish_path(path_pub, points):
    # Wait a bit to ensure the publisher is ready (optional)
    rospy.sleep(0.3)


    # Create a Path message
    path_msg = Path()
    path_msg.header = Header()
    path_msg.header.stamp = rospy.Time.now()
    path_msg.header.frame_id = "map"  # Change to your desired frame, e.g., "odom", "map", etc.

    # Convert each [x, y] point to a PoseStamped and add to path
    for i, (x, y, yaw) in enumerate(points):
        pose_stamped = PoseStamped()
        pose_stamped.header = Header()
        pose_stamped.header.stamp = rospy.Time.now()
        pose_stamped.header.frame_id = path_msg.header.frame_id
        pose_stamped.pose.position = Point(x=x, y=y, z=0.0)
        quat = quaternion_from_euler(0, 0, yaw)  # roll=0, pitch=0, yaw=yaw
        pose_stamped.pose.orientation = Quaternion(*quat)  # Identity quaternion (no rotation)
        path_msg.poses.append(pose_stamped)

    # Publish the path once (or in a loop)
    rate = rospy.Rate(1)  # 1 Hz
    while not rospy.is_shutdown():
        path_pub.publish(path_msg)
        rospy.loginfo("Published path with %d poses", len(path_msg.poses))
        rate.sleep()


if __name__ == "__main__":

    huanjingxi_veh2sim = np.array([[ 7.65145670e-01,  6.42660948e-01,  2.63466002e-02,  2.75466369e+01],
                                    [ 6.42482147e-01, -7.66406328e-01,  1.85030842e-02,  1.32791805e+01],
                                    [ 3.21126418e-02,  2.72308637e-03, -9.99091984e-01,  4.20673367e-01],
                                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]])


    sim2veh = np.linalg.inv(huanjingxi_veh2sim)


    path_pub = rospy.Publisher('/my_path', Path, queue_size=10)

    ############## Config
    cfg = TrainConfig()

    cfg.env.collision.collide_stop = True
    cfg.agent.action.use_experience_mean_action = False

    cfg.env.simulator.scene_name_list = (
                "/path/to/ParkingWorld/scene/huanjingxi_u",
            )


    ############## Model
    if cfg.agent.policy_type == "sac":
        rl_agent = SACAgent(cfg.agent, use_dropout=False)
    elif cfg.agent.policy_type == "ppo":
        rl_agent = PPOAgent(cfg.agent, use_dropout=False)
    else:
        raise NotImplementedError


    e2e_model_obj = E2EModelManager(train_param_cfg=cfg.param,
                                    rl_agent=rl_agent,
                                    rs_planner=None,
                                    checkpoint_path=cfg.agent.agent_ckpt)

    data_interface_obj = DataInterface(agent_cfg=cfg.agent, val_save_video=cfg.agent.visualization.val_save_video,
                                       val_show_cv_image=cfg.agent.visualization.val_show_cv_image)


    env_obj = Environment(env_cfg=cfg.env, bev_cfg=cfg.agent.bev, data_interface_obj=data_interface_obj)
    episode_obj = EpisodeManagerSingleThread(cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
                                             step_num_init=cfg.agent.step_num_init, use_log=False)
    ##################################

    episode_obj.reset(0, use_rs_planner=False, reset_mode="interaction") # input

    print(env_obj.sim_toolkit_obj.state2d.loc.x, env_obj.sim_toolkit_obj.state2d.loc.y, env_obj.sim_toolkit_obj.state2d.heading)
    initial_global_map = copy.deepcopy(env_obj.sim_toolkit_obj.sim_toolkit_interface_obj.get_global_map())


    initial_state = copy.deepcopy(env_obj.sim_toolkit_obj.state2d)


    success_wo_collision, action_list = episode_obj.evaluate_one()


    print("success_wo_collision: ", success_wo_collision)
    # print("trajectory: ", trajectory_down)
    # print("world_trajectory: ", world_point_down)

    if success_wo_collision:
        trajectory = [(0.0, 0.0, 0.0)]
        for action in action_list:
            trajectory = episode_obj.target_input_predict_obj.get_trajectory(action, trajectory)

        ego_trajectory_down = trajectory[::10]

        world_point_down = []
        for traj_point in ego_trajectory_down:
            x_world, y_world = initial_state.point_2d_ego_to_world(traj_point[:2]).tolist()
            yaw_world = initial_state.angle_ego_to_world(traj_point[2])
            world_point_down.append([x_world, y_world, yaw_world])

        world_trajectory_down = transform_path_2d_with_yaw(sim2veh, world_point_down)


        publish_path(path_pub, ego_trajectory_down)

        for world_item in world_point_down:
            pixel_point = env_obj.sim_toolkit_obj.pcl_image_obj.world_to_pixel(world_item[:2])

            cv2.circle(initial_global_map, pixel_point, radius=1, color=(0, 0, 255), thickness=-1)  # thickness=-1 表示实心
        initial_global_map = cv2.resize(initial_global_map, (initial_global_map.shape[1] // 3, initial_global_map.shape[0] // 3))
        cv2.imshow("test", initial_global_map)
        cv2.waitKey(0)



    else:
        print("Don't have valid trajectory!")


