import sys
sys.path.append("../")

import os
import time
import torch
from PIL import Image as PILImage
import torchvision.transforms.functional as TF
import random


from src.config.configs import EnvConfig
from src.config.config_utils import BEVConfig
# from src.reap_utils.transformation_utils import TransformationUtils
from src.reap_utils.camera_utils import process_images, CameraInfoParser
from src.interface.data_interface import DataInterface
from src.reap_utils.vehicle_utils import *
from src.env.utils.reward_utils import Reward
from src.simulator.sim_toolkit_main import SimToolkit, SimToolkitConfig




# from src.simulator.simulator_ros import Simulator_ROS
# from src.simulator.simulator_wo_ros import Simulator_wo_ROS
# from src.simulator.simulator_toolkit.sim_toolkit_train import SimToolkit, AgentInterface


class Environment:
    def __init__(self, env_cfg: EnvConfig, bev_cfg: BEVConfig, data_interface_obj: DataInterface = None, process_index=0):
        self.env_cfg = env_cfg
        self.bev_cfg = bev_cfg

        self.scene_path_list = env_cfg.simulator.scene_name_list

        # 相机处理部分
        self.cam_info_dir = os.path.join(self.env_cfg.simulator.simulator_path, "render_gs")
        self.camera_info_obj = CameraInfoParser(self.cam_info_dir, self.env_cfg.simulator.camera_file_name)

        self.process_index = process_index


        self.t = 0.0

        self.last_actions = None

        # self.map = ParkingMap(self.env_cfg)

        # self.vehicle = Vehicle(
        #     wheel_base=self.env_cfg.simulator.vehicle.wheel_base,
        #     step_len=self.env_cfg.action.step_length,
        #     speed_range=self.env_cfg.action.valid_speed,
        #     angle_range=self.env_cfg.action.valid_steer
        # )

        # self.observation_space = {}

        self.state_list = []

        self.scene_index = None
        self.eposide_index = None

        self.gs_cv_images = None
        self.occ_cv_image = None
        self.psd_cv_image = None
        self.target_cv_image = None


        # self.target_box_cv_image = None
        # self.target_input_cv_image = None
        # self.target_gt_cv_image = None
        # self.global_bev_map = None
        # self.free_space_map = None
        # self.free_space_box = None

        # self.occ_cv_image_near = None

        # self.trajectory_image = None

        # self.obstacle_linear_rings = None
        # self.obstacle_tree = None
        # self.prepared_obstacles = None

        # self.gt_dest_point = None
        # self.disturb_dest_point = None


        # self.free_space_obj = FreeSpaceTask(vehicle_cfg=self.env_cfg.simulator.vehicle, bev_cfg=bev_cfg)
        # self.transformation_utils = TransformationUtils(bev_cfg=bev_cfg)

        # self.action_filter = ActionMask()

        self.stuck_cnt = 0

        self.sim_toolkit_obj = None
        self.sim_toolkit_obj_list = []

        self.reward_obj = None

        if process_index == 0:
            from src.interface.visualization_interface import Visualization
            self.visual_obj = Visualization(vehicle_cfg=self.env_cfg.simulator.vehicle,
                                            bev_cfg=bev_cfg,
                                            camera_list=self.env_cfg.simulator.camera_list,
                                            data_interface_obj=data_interface_obj)


    def set_scene_index(self, scene_index):
        self.scene_index = scene_index
        self.reward_obj.set_scene_index(scene_index)

    def ensure_sim_toolkits_loaded(self):
        """确保所有场景的 SimToolkit 已加载（用于收集车位信息等）。"""
        if self.sim_toolkit_obj_list:
            return
        for scene_item in self.scene_path_list:
            render_type = "2.5d" if scene_item.find("danshui") != -1 else "2d"
            sim_toolkit_cfg = SimToolkitConfig(
                scene_path=scene_item,
                gaussian_project_dir=self.env_cfg.gaussian_project_dir,
                camera_para=os.path.join(self.cam_info_dir, "camera_para_four.json"),
                third_persp_camera_para=os.path.join(self.cam_info_dir, "camera_para_one.json"),
                process_index=self.process_index,
                render_type=render_type,
                simulator=self.env_cfg.simulator,
                eval_third_person_ego_gs_ply=getattr(self.env_cfg, "eval_third_person_ego_gs_ply", ""),
                eval_third_person_slot_follow_ego=self.env_cfg.eval_third_person_slot_follow_ego,
            )
            self.sim_toolkit_obj_list.append(SimToolkit(sim_toolkit_cfg, interaction_select=False))
            self.sim_toolkit_obj_list[-1].pend()

    def collect_all_slots(self):
        """收集所有场景中有效的 (scene_id, slot_index) 对。需先调用 ensure_sim_toolkits_loaded。"""
        self.ensure_sim_toolkits_loaded()
        result = []
        for scene_id, sim_toolkit in enumerate(self.sim_toolkit_obj_list):
            slot_indices = sim_toolkit.bev_obj.get_valid_slot_indices()
            for si in slot_indices:
                result.append((scene_id, si))
        return result

    def reset(self, scene_id: int = None, eposide: int = None, use_rs_planner: bool = True, reset_mode="random", target_index=None):

        self.t = 0.0

        mode = "load" # load restart

        self.last_actions = None

        # print("scene_id: ", scene_id)

        if mode == "restart":
            if self.sim_toolkit_obj is not None:
                self.sim_toolkit_obj.release()
                del self.sim_toolkit_obj
                self.sim_toolkit_obj = None

            render_type = "2.5d" if self.scene_path_list[scene_id].find("danshui") != -1 else "2d"

            sim_toolkit_cfg = SimToolkitConfig(
                scene_path=self.scene_path_list[scene_id],
                gaussian_project_dir=self.env_cfg.gaussian_project_dir,
                camera_para=os.path.join(self.cam_info_dir, "camera_para_four.json"),
                third_persp_camera_para=os.path.join(self.cam_info_dir, "camera_para_one.json"),
                process_index=self.process_index,
                render_type=render_type,
                simulator=self.env_cfg.simulator,
                eval_third_person_ego_gs_ply=getattr(self.env_cfg, "eval_third_person_ego_gs_ply", ""),
                eval_third_person_slot_follow_ego=self.env_cfg.eval_third_person_slot_follow_ego,
            )

            self.sim_toolkit_obj = SimToolkit(sim_toolkit_cfg, interaction_select=False)

            self.sim_toolkit_obj.reset_simulator(reset_mode=reset_mode, target_index=target_index)
        elif mode == "load":
            if not self.sim_toolkit_obj_list:
                for scene_item in self.scene_path_list:

                    render_type = "2.5d" if scene_item.find("danshui") != -1 else "2d"
                    sim_toolkit_cfg = SimToolkitConfig(
                        scene_path=scene_item,
                        gaussian_project_dir=self.env_cfg.gaussian_project_dir,
                        camera_para=os.path.join(self.cam_info_dir, "camera_para_four.json"),
                        third_persp_camera_para=os.path.join(self.cam_info_dir, "camera_para_one.json"),
                        process_index=self.process_index,
                        render_type=render_type,
                        simulator=self.env_cfg.simulator,
                        eval_third_person_ego_gs_ply=getattr(self.env_cfg, "eval_third_person_ego_gs_ply", ""),
                        eval_third_person_slot_follow_ego=self.env_cfg.eval_third_person_slot_follow_ego,
                    )
                    self.sim_toolkit_obj_list.append(SimToolkit(sim_toolkit_cfg, interaction_select=False))
                    self.sim_toolkit_obj_list[-1].pend()

            self.sim_toolkit_obj = self.sim_toolkit_obj_list[scene_id]

            # 重新设置起始位置
            # self.sim_toolkit_obj.x_init, self.sim_toolkit_obj.y_init, self.sim_toolkit_obj.yaw_init = 1.835250191946833, 5.069895048646151, -3.064573771954625
            # self.sim_toolkit_obj.pose_reset(reset_mode="interaction", target_index=self.sim_toolkit_obj.bev_obj.target_index)

            for index in range(len(self.sim_toolkit_obj_list)):
                self.sim_toolkit_obj_list[index].pend()

            self.sim_toolkit_obj.reset_simulator(reset_mode=reset_mode, target_index=target_index)


        while self.sim_toolkit_obj.target_index is None:
            print("Waiting for target polygon...")
            continue

        # 奖励部分
        self.reward_obj = Reward(reward_cfg=self.env_cfg.reward,
                                 simulator_obj=self.sim_toolkit_obj,
                                 tolerant_time=self.env_cfg.episode_finish.tolerant_time
                                 )


        self.set_scene_index(scene_id)
        self.set_episode(eposide)

        # 评估时 use_rs_planner=False，直接禁用 RS，不参与随机逻辑
        if not use_rs_planner:
            self.sim_toolkit_obj.set_planning_flag(False)
        else:
            # 训练时：按 rs_use_frequency 随机决定本 episode 是否用 RS
            rs_use_frequency = 0.5 if (eposide is not None and eposide < 5000) else 0.1
            if random.random() > 1 - rs_use_frequency:
                print("Use rs")
                self.sim_toolkit_obj.set_planning_flag(True)
            else:
                self.sim_toolkit_obj.set_planning_flag(False)
                print("Don't use rs")


        # self.map = ParkingMap(self.env_cfg)
        # initial_state = self.map.reset(start_id, target_id, self.env_cfg.simulator.grid_map_path_list[scene_id], reverse_time=reverse_time)
        # self.vehicle.reset(initial_state)

        # self.gt_dest_point = self.get_target_point_gt()
        # self.disturb_dest_point = self.get_target_point_disturb()

        # # 构建障碍物linearring
        # self.obstacle_linear_rings = [obs.shape for obs in self.map.obstacles]
        # 构建空间索引
        # self.obstacle_tree = STRtree(self.obstacle_linear_rings)
        # # 预处理障碍物几何
        # self.prepared_obstacles = {id(ring): prep(ring) for ring in self.obstacle_linear_rings}

        observation, _ = self.get_obs()

        self.reward_obj.reset()

        return observation

    def step(self, action=np.array([0.0, 0.0]), target_predict_from_action=None, use_rs=True):
        # 获取观测和状态信息
        obs, info = self.get_obs(action, target_predict_from_action=target_predict_from_action)
        # 环境内部（env.step）会根据 use_rs 决定是否向仿真器要 RS 规划结果，并把规划结果放进 info['path_to_dest'] 中
        info['path_to_dest'] = self.sim_toolkit_obj.get_planning_ret()
        if info['path_to_dest'] is not None:
            self.reward_obj.set_rs_flag()
            if self.sim_toolkit_obj.get_planning_flag():
                self.reward_obj.set_rs_reward()
            else:
                self.reward_obj.reset_rs_reward()
            self.sim_toolkit_obj.set_planning_flag(False)

        # 计算奖励（根据status）
        reward = self.reward_obj.get_reward(info)
        # 判断是否结束，done = True 当且仅当 status != Status.PARKING_STAGE
        status = info["status"]
        done = False if status == Status.PARKING_STAGE else True
        if done:
            print("-----------------------------")
            print("Finish status: {} 🍀🍀🍀🍀".format(status))

        return obs, reward, done, info


    def _detect_collision(self):
        return self.sim_toolkit_obj.get_collision()

    def _check_long_time_stuck(self):
        # 如果连续卡住步数 > 阈值，认为长时间卡住
        return self.stuck_cnt > self.env_cfg.collision.stuck_stage_threshold

    def _check_outbound(self):
        dis, _ = self.sim_toolkit_obj.get_distance_and_angle_with_target_slot()
        # 如果距离目标车位 > 阈值，认为越界
        return dis > self.env_cfg.episode_finish.target_distance_threshold

    def _check_arrived(self):
        # if self.eposide_index is not None:
        #     box_arrive_threshold = 0.98 if self.eposide_index < START_RS_DROP_RATE_EPOCH and self.run_mode == "train" else ARRIVE_PERCENTAGE

        # angle_arrive_threshold = self.env_cfg.episode_finish.angle_arrive_threshold
        # if self.get_box_overlap() > box_arrive_threshold and self.calculate_abs_delta_angle() < angle_arrive_threshold:
        #     return True
        # return False
        # 条件1: 车辆与目标车位的重叠度 > 阈值
        condition1 = self.sim_toolkit_obj.get_overlap_with_target_slot() > self.env_cfg.episode_finish.arrive_percentage
        # 条件2: 车辆朝向与目标车位朝向的夹角 < 阈值
        condition2 = abs(np.rad2deg(self.sim_toolkit_obj.get_target_rad_in_ego())) < self.env_cfg.episode_finish.angle_arrive_threshold

        return condition1 and condition2



    def set_episode(self, eposide_index):
        self.eposide_index = eposide_index

    def _check_time_exceeded(self):
        # 如果累计时间步数 > 容忍时间，认为超时
        return self.t > self.env_cfg.episode_finish.tolerant_time

    def _check_status(self):
        # if self._detect_collision():
        #     return Status.COLLIDED
        # if self._check_long_time_stuck():
        #     return Status.LONG_TIME_STUCK
        # if self._detect_outbound():
        #     return Status.OUTBOUND
        # if self._check_arrived():
        #     return Status.ARRIVED
        # if self._check_time_exceeded():
        #     return Status.OUTTIME

        # if self.sim_toolkit_obj.get_collision():
        #     return Status.COLLIDED
        # if self._check_long_time_stuck():
        #     return Status.LONG_TIME_STUCK

        if self._check_outbound():
            return Status.OUTBOUND
        if self._check_arrived():
            return Status.ARRIVED
        if self._check_time_exceeded():
            return Status.OUTTIME

        return Status.PARKING_STAGE


    def get_obs(self, actions: np.ndarray = np.array([0.0, 0.0]), target_predict_from_action=None):

        t1 = time.time()
        # 初始化变量
        collide = False
        stuck_flag = False
        arrive = False
        collision_rate_calculate_info = False

        total_action_num, skip_action_num, collision_percentage = 0, 0, 0


        t2 = time.time()

        state_list = [copy.deepcopy(self.sim_toolkit_obj.state2d)]


        env_observation = {}

        if len(actions) % 2 != 0:
            raise ValueError(f"Expected even-length actions array, got: {actions}")

        esdf_val = 1
        # 在动作执行循环中检查是否碰撞、到达、超时
        for index in range(0, len(actions), 2):
            steer, speed = actions[index], actions[index + 1]

            action = np.array([steer, speed])

            t3 = time.time()
            total_action_num = total_action_num + self.env_cfg.action.num_step

            last_pose = self.sim_toolkit_obj.sim_toolkit_interface_obj.get_pose_2d()
            for simu_step_num in range(self.env_cfg.action.num_step):
                # 执行动作
                if simu_step_num != self.env_cfg.action.num_step - 1:
                    next(self.sim_toolkit_obj.run(action=action, fast_yield=True))
                    # t3 = time.time()
                else:
                    env_observation = next(self.sim_toolkit_obj.run(action=action))

                # env_observation = next(self.sim_toolkit_obj.run(action=action))

                esdf_val = min(self.sim_toolkit_obj.sim_toolkit_interface_obj.get_esdf_value(), esdf_val)

                state_list.append(self.sim_toolkit_obj.state2d)
                # 优先级1: 检查是否到达（最高优先级，立即停止）
                if self._check_arrived():
                    arrive = True
                    # print("arrive")
                    env_observation = next(self.sim_toolkit_obj.run(action=[0., 0.]))
                    break
                # 优先级2: 检查碰撞（如果配置了碰撞停止）
                if self._detect_collision():
                    # print("Original collision detected！！！")
                    collide = True
                    collision_rate_calculate_info = True
                    skip_action_num = skip_action_num + self.env_cfg.action.num_step - simu_step_num

                    # self.vehicle.retreat(prev_info)
                    # state_list[-1] = self.vehicle.state # 状态列表回滚
                    env_observation = next(self.sim_toolkit_obj.run(action=[0., 0.]))

                    break
           
            cur_pose = self.sim_toolkit_obj.sim_toolkit_interface_obj.get_pose_2d()
            stuck_flag = np.linalg.norm([cur_pose[0] - last_pose[0], cur_pose[1] - last_pose[1]]) < 0.01


            t4 = time.time()
            if collide and self.env_cfg.collision.use_point_collision_reward:
                collision_percentage = skip_action_num / total_action_num
            # 如果到达或碰撞，跳出外层循环
            if arrive:
                break

            if collision_rate_calculate_info:
                break


        self.state_list = state_list
        self.t += 1
        self.reward_obj.set_t(self.t)
        # t3 = time.time()

        while env_observation == {}:
            env_observation = next(self.sim_toolkit_obj.run(action=[0., 0.]))
            # print("update wait")

        observation = self.render(env_observation, target_predict_from_action=target_predict_from_action)
        # t4 = time.time()
        # t5 = time.time()

        # print("time: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3), " ", 1000 * (t5 - t4) )

        self.last_actions = actions

        # stuck_flag = self._get_stuck(state_list)
        # self.stuck_cnt = self.stuck_cnt + 1 if stuck_flag else 0
        # 最终状态判断
        if arrive:
            status = Status.ARRIVED
        elif collide and self.env_cfg.collision.collide_stop:
            status = Status.COLLIDED
        else:
            # 优先级3: 检查其他终止条件（越界、超时等）
            status = self._check_status()
        t5 = time.time()
        info = {'collision_rate_calculate_info': collision_rate_calculate_info,
                "status": status,
                "state_list": state_list,
                "collision_percentage": collision_percentage,
                "stuck_flag": stuck_flag,
                "esdf_val": esdf_val,
                # "vehicle_box": self.vehicle.box,
                # "backbone_vehicle_box": self.vehicle.box_backbone
        }
        t6 = time.time()
        # print("time: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3), " ", 1000 * (t5 - t4), " ", 1000 * (t6 - t5))
        return observation, info


    def _get_stuck(self, state_list: List[State]):
        prev_state, curr_state = state_list[0], state_list[-1]

        DISTANCE_THRESHOLD = 0.01
        ANGLE_THRESHOLD = 1 * np.pi / 180

        distance_condition = curr_state.loc.distance(prev_state.loc) < DISTANCE_THRESHOLD
        angle_condition = curr_state.heading - prev_state.heading < ANGLE_THRESHOLD
        return distance_condition and angle_condition


    def apply_random_affine_perturbation(self, tensor, max_translate, max_rotate_deg):
        """
        对输入 tensor 添加随机平移和旋转扰动

        Args:
            tensor: torch.Tensor, shape = [1, 3, H, W]
            max_translate: 最大平移像素数（正负）
            max_rotate_deg: 最大旋转角度（正负）

        Returns:
            扰动后的 tensor，形状不变
        """
        assert tensor.dim() == 4 and tensor.shape[1] == 3, "Expected tensor shape [1, 3, H, W]"

        # 平移范围 [-max_translate, max_translate]
        tx = random.uniform(-max_translate, max_translate)
        ty = random.uniform(-max_translate, max_translate)

        # 旋转角度范围 [-max_rotate_deg, max_rotate_deg]
        angle = random.uniform(-max_rotate_deg, max_rotate_deg)

        # 对每张图片进行变换
        out = TF.affine(
            tensor[0],  # remove batch dim
            angle=angle,
            translate=[tx, ty],
            scale=1.0,
            shear=[0.0, 0.0],
            interpolation=TF.InterpolationMode.NEAREST,
            fill=1.0  # 填充值为 1.0
        )

        return out.unsqueeze(0)  # 加回 batch dim


    def render(self, env_observation, target_predict_from_action=None):

        observation = {}

        # 这里应该都是BGR通道，不是RGB通道
        # self.occ_cv_image = cv2.resize(env_observation["occ"], (400, 400))
        self.occ_cv_image = env_observation["occ"]
        occ_torch_image = torch.from_numpy(self.occ_cv_image.astype(np.float32) / 255).permute(2, 0, 1).long()
        observation["occ_2d"] = occ_torch_image.unsqueeze(0)

        # self.psd_cv_image = cv2.resize(cv2.cvtColor(env_observation["psd"], cv2.COLOR_GRAY2BGR), (400, 400))
        self.psd_cv_image = cv2.cvtColor(env_observation["psd"], cv2.COLOR_GRAY2RGB)
        psd_torch_image = torch.from_numpy(self.psd_cv_image.astype(np.float32) / 255).permute(2, 0, 1)
        observation["psd_2d"] = psd_torch_image.unsqueeze(0)

        # cv2.imshow("test", self.psd_cv_image)
        # cv2.waitKey(1)


        # self.target_cv_image = cv2.resize(cv2.cvtColor(env_observation["target"], cv2.COLOR_GRAY2BGR), (400, 400))
        self.target_cv_image = cv2.cvtColor(env_observation["target"], cv2.COLOR_GRAY2RGB)
        target_torch_image = torch.from_numpy(self.target_cv_image.astype(np.float32) / 255).permute(2, 0, 1)
        observation["target_gt"] = target_torch_image.unsqueeze(0)

        if self.env_cfg.target_disturb:
            random_pixel = int(self.env_cfg.target_random_range / self.bev_cfg.bev_resolution)
            observation["target_disturb"] = self.apply_random_affine_perturbation(observation["target_gt"],
                                                                   max_translate=random_pixel,
                                                                   max_rotate_deg=self.env_cfg.target_random_degree)
        else:
            observation["target_disturb"] = target_torch_image.unsqueeze(0)


        # self.target_gt_cv_image = target_cv_image

        rendered_images = []
        for camera_name in self.env_cfg.simulator.camera_list:
            rendered_images.append(env_observation[camera_name])
        self.gs_cv_images = cv2.hconcat(rendered_images)
        gs_pil_image = PILImage.fromarray(cv2.cvtColor(self.gs_cv_images, cv2.COLOR_BGR2RGB))
        gs_pil_images = {}
        width, height = gs_pil_image.size
        num_slices = len(self.env_cfg.simulator.camera_list)
        slice_width = width // num_slices
        for index, image_tag in enumerate(self.env_cfg.simulator.camera_list):
            left = index * slice_width
            right = (index + 1) * slice_width
            gs_pil_images[image_tag] = gs_pil_image.crop((left, 0, right, height))

        process_camera = process_images(self.camera_info_obj, gs_pil_images,
                                        camera_list=self.env_cfg.simulator.camera_list,
                                        use_domain_adaptation=self.env_cfg.simulator.use_domain_adaptation)

        observation["img_e2e"] = process_camera["images"].unsqueeze(0)
        observation["intrinsics"] = process_camera["intrinsics"].unsqueeze(0)
        observation["extrinsics"] = process_camera["extrinsics"].unsqueeze(0)

        return observation
