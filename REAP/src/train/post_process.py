import cv2
import torch
import torch.nn.functional as F
import numpy as np

from src.config.config_utils import ActionConfig, VehicleConfig
from src.reap_utils.vehicle_utils import get_ego_image_utils
from src.reap_utils.vehicle_utils import Vehicle, State

from src.config.configs import AgentConfig



class OccPredictTask:
    def __init__(self, action_cfg: ActionConfig, vehicle_cfg: VehicleConfig, discrete_actions, img_size, bev_grid_per_meter):
        self.action_cfg = action_cfg
        self.vehicle_cfg = vehicle_cfg


        self.vehicle = Vehicle(wheel_base=self.vehicle_cfg.wheel_base,
                               step_len=self.action_cfg.step_length,
                               speed_range=self.action_cfg.valid_speed,
                               angle_range=self.action_cfg.valid_steer
                               )

        self.discrete_actions = discrete_actions

        self.img_size = img_size

        self.bev_grid_per_meter = bev_grid_per_meter

        self.rotation_matrix_list = []
        self.rotation_matrix_list_cv = []
        for index in range(len(discrete_actions)):
            discrete_action = discrete_actions[index]
            ego_pose = self.get_next_ego_pose(discrete_action).get_pos()
            self.rotation_matrix_list.append(self.get_rotation_matrix(self.img_size, ego_pose, use_opencv_or_torch_dir="torch"))
            self.rotation_matrix_list_cv.append(self.get_rotation_matrix(self.img_size, ego_pose, use_opencv_or_torch_dir="opencv"))

        # self.rotation_matrices = torch.tensor(self.rotation_matrix_list, dtype=torch.float32).cuda()
        np_array = np.array(self.rotation_matrix_list)  # 转为 (N, 3, 3) 之类的 numpy 数组
        self.rotation_matrices = torch.from_numpy(np_array).float().cuda()


        self.num_rotations = len(self.rotation_matrices)

        self.grid = F.affine_grid(self.rotation_matrices, (self.num_rotations, 1, *self.img_size), align_corners=False)



    def get_next_ego_pose(self, action):
        ego_pose = State(vehicle_set_cfg=self.vehicle_cfg.vehicle_set, raw_state=(0.0, 0.0, 0.0))
        for _ in range(self.action_cfg.num_step):
            ego_pose = self.vehicle.kinetic_model.step(ego_pose, action)
        return ego_pose

    def get_predict_images(self, image):
        # import time

        # t1 = time.time()
        # image_tensor = torch.tensor(image[..., 0] / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()
        image_tensor = torch.tensor(image / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()

        # t2 = time.time()
        # 使用 grid_sample 应用仿射变换
        transformed_images = F.grid_sample(
            image_tensor.expand(self.num_rotations, -1, -1, -1),  # 扩展 batch 维度
            self.grid,
            mode='nearest',  # 插值模式
            padding_mode='border',  # 边界填充模式
            align_corners=False
        )
        # t3 = time.time()

        # transformed_images_cv = transformed_images.permute(0, 2, 3, 1).cpu().numpy()
        # t4 = time.time()

        # new_image_list = []
        # for rotation_matrix in self.rotation_matrix_list_cv:
        #     new_img = cv2.warpAffine(image[...,0], rotation_matrix, self.img_size,
        #                                       flags=cv2.INTER_NEAREST,
        #                                        borderMode=cv2.BORDER_CONSTANT,
        #                                        borderValue=(255, 255, 255))
        #     new_image_list.append(new_img)

        # print(1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3))
        return transformed_images


    def get_rotation_matrix(self, img_size, ego_pose, use_opencv_or_torch_dir="torch"):
        # 获取图像的高度和宽度
        height, width = img_size

        # 提取 ego_pose 中的信息
        x, y, angle = ego_pose

        # 将 x 和 y 转换为像素坐标，并取反（因为图像变化与车辆变化相反）
        x_pixel = -x * self.bev_grid_per_meter
        y_pixel = -y * self.bev_grid_per_meter


        # 将角度从弧度制转换为角度制
        # 车辆坐标系与opencv旋转方向相同：图像坐标系与车辆坐标系旋转方向相反, 图像坐标系与opencv旋转方向相反（opencv逆时针旋转为正向，图像坐标系顺时针旋转为正向)
        # 车辆坐标系与torch旋转方向相反：图像坐标系与车辆坐标系旋转方向相反, 图像坐标系与torch旋转方向相同（torch顺时针旋转为正向，图像坐标系顺时针旋转为正向)
        if use_opencv_or_torch_dir == "torch":
            angle_deg = -np.degrees(angle)
            rotation_matrix = cv2.getRotationMatrix2D((0.0, 0.0), angle_deg, 1.0)

            rotation_matrix[0, 2] = -x_pixel
            rotation_matrix[1, 2] = -y_pixel
            rotation_matrix[0, 2] /= (self.img_size[0] / 2)
            rotation_matrix[1, 2] /= (self.img_size[1] / 2)
        elif use_opencv_or_torch_dir == "opencv":
            angle_deg = np.degrees(angle)
            center = (width / 2  - 1, height/ 2 - 1)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

            rotation_matrix[0, 2] += x_pixel
            rotation_matrix[1, 2] += y_pixel


        return rotation_matrix




class ReviseAction:
    def __init__(self, agent_cfg: AgentConfig, action_cfg: ActionConfig, occ_image_near, ego_image_near, occ_kernel_size=0, ego_kerne_size=1):
        self.bev_cfg = agent_cfg.bev
        self.vehicle_cfg = agent_cfg.vehicle
        self.action_cfg = action_cfg

        self.occ_image_near = self.get_predict_occ_image_near(occ_image_near, kernel_size=occ_kernel_size)

        self.ego_image_edge_dia = self.get_ego_image_dia(ego_image_near, kernel_size=ego_kerne_size)

    def fast_binary_edge(self, image):
        """
        从仅包含0和255的图像中提取边缘，边缘为255，其余为0。
        非常快速，适用于简单轮廓图。
        """
        binary = (image > 0).astype(np.uint8)

        # 上下左右平移后的差异
        edge = np.zeros_like(binary, dtype=np.uint8)
        edge[:-1, :] |= (binary[:-1, :] != binary[1:, :])  # 下
        edge[1:, :] |= (binary[1:, :] != binary[:-1, :])  # 上
        edge[:, :-1] |= (binary[:, :-1] != binary[:, 1:])  # 右
        edge[:, 1:] |= (binary[:, 1:] != binary[:, :-1])  # 左

        return edge * 255

    def get_predict_occ_image_near(self, occ_image_near, kernel_size=1):

        predict_occ_image_near_filter = self.fast_majority_filter(occ_image_near)

        if kernel_size > 0:
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            return cv2.erode(predict_occ_image_near_filter, kernel, iterations=1)
        else:
            return predict_occ_image_near_filter

    # def majority_filter(self, image):
    #     """
    #     对二值图像使用3x3滑窗众数滤波，去除孤立噪点
    #     输入图像为uint8类型，像素值为0或255
    #
    #     Returns:
    #         处理后的图像
    #     """
    #     # 将255转换成1来简化众数处理
    #     binary = (image > 0).astype(np.uint8)
    #
    #     def window_mode(window):
    #         counts = np.bincount(window.astype(int))
    #         return np.argmax(counts)
    #
    #     # 应用滑动窗口
    #     filtered = generic_filter(binary, function=window_mode, size=3)
    #
    #     # 恢复255的格式
    #     return (filtered * 255).astype(np.uint8)

    def fast_majority_filter(self, image):
        """
        对二值图像应用快速3x3多数滤波（近似众数），用于去除噪点。
        """
        # 转换为0/1图像
        binary = (image > 0).astype(np.uint8)

        # 使用卷积统计每个3x3窗口中1的个数
        kernel = np.ones((3, 3), dtype=np.uint8)
        summed = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)

        # 如果窗口中1的个数 ≥ 5，则设为1（多数）
        majority = (summed >= 5).astype(np.uint8)

        # 转回255的图像
        return majority * 255

    def get_ego_image_dia(self, ego_image_near, kernel_size):
        vehicle_edge = self.fast_binary_edge(ego_image_near)

        if kernel_size > 0:
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            return cv2.dilate(vehicle_edge, kernel, iterations=1)
        else:
            return vehicle_edge

    def get_rotate_occ_image(self, action):
        collision_agent = OccPredictTask(action_cfg=self.action_cfg,
                                         vehicle_cfg=self.vehicle_cfg,
                                         img_size=(self.bev_cfg.bev_image_size_near, self.bev_cfg.bev_image_size_near),
                                        discrete_actions=[action],
                                        bev_grid_per_meter=self.bev_cfg.bev_grid_per_meter_near)
        predict_occ_image_near_after_rot = collision_agent.get_predict_images(self.occ_image_near).squeeze().cpu().numpy().squeeze() * 255
        return predict_occ_image_near_after_rot.astype(np.uint8)

    def action_dist(self, try_action, ref_action):
        steer_try, speed_try = try_action
        steer_ref, speed_ref = ref_action

        # steer_max = self.action_cfg.valid_steer[1]
        # speed_max = self.action_cfg.valid_speed[1]
        #
        # steer_try, steer_ref = steer_try / steer_max, steer_ref / steer_max
        # speed_try, speed_ref = speed_try / speed_max, speed_ref / speed_max


        # if np.sign(speed_ref) != np.sign(speed_try) and speed_ref != 0 and speed_try != 0:
        #     speed_try *= -1
        #     steer_try *= -1

        dist_score = np.linalg.norm(np.array([steer_try, speed_try]) - np.array([steer_ref, speed_ref]))

        small_speed_penalty = 0
        # if abs(speed_try) < 0.1:
        #     small_speed_penalty = 20.0
        # elif abs(speed_ref) < 0.2:
        #     small_speed_penalty = 10.0
        # elif abs(speed_ref) < 0.3:
        #     small_speed_penalty = 5.0
        # elif abs(speed_ref) < 0.4:
        #     small_speed_penalty = 2.0
        # elif abs(speed_ref) < 0.5:
        #     small_speed_penalty = 1.0
        return dist_score + small_speed_penalty

    def get_safety_action(self, action):
        """
        在给定固定方向 (steer) 和目标速度 (speed) 的前提下，寻找最大可行的安全速度（正负皆可）。
        使用二分查找，精度控制在 0.1 以内，最终速度必须是安全的。

        Args:
            action (tuple): (steer, speed)

        Returns:
            (steer, safe_speed): 安全的动作
        """
        steer, target_speed = action


        # Step1: 如果目标速度本身安全，直接返回
        safety_flag, ego, rotate_occ = self.action_safety((steer, target_speed))
        if safety_flag:
            return np.array([steer, target_speed]), ego, rotate_occ

        # Step2: 二分法尝试当前方向最大可行速度
        unsafe = target_speed
        safe = 0.0

        eps = 0.1  # 小于 0.1，防止精度误差
        safe_list, unsafe_list = [safe], [unsafe]
        while abs(unsafe - safe) > eps:
            mid = (safe + unsafe) / 2.0
            safety_flag, ego, rotate_occ = self.action_safety((steer, target_speed))
            if safety_flag:
                safe = mid  # mid 是安全的，向极端推进
                safe_list.append(safe)
            else:
                unsafe = mid  # mid 不安全，回退一点
                unsafe_list.append(unsafe)

        # 将最后验证通过的 safe 向 0.1 粒度下取整，确保安全
        # safe_speed = random.choice(safe_list)
        safe_speed = max(safe_list, key=abs) # 选择安全列表中的最大速度
        if abs(safe_speed) > 0.2:
            return np.array([steer, target_speed]), ego, rotate_occ


        # Step 3&4: 联合 steer 和 speed 微调，进行组合动作搜索
        steer_candidates = [steer + delta for delta in [0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.4, 0.4]]
        speed_candidates = [
            target_speed,
            -target_speed,
            0.3 * np.sign(target_speed),  # 小幅前进/后退
            -0.3 * np.sign(target_speed),  # 小幅前进/后退
        ]

        best_action = None
        for steer_try in steer_candidates:
            for speed_try in speed_candidates:
                steer_try = max(min(steer_try, self.action_cfg.valid_steer[1]), self.action_cfg.valid_steer[0])
                speed_try = max(min(speed_try, self.action_cfg.valid_speed[1]), self.action_cfg.valid_speed[0])
                if abs(speed_try) < 0.2:
                    continue  # 跳过几乎为0的动作
                flag, ego, rotate_occ = self.action_safety((steer_try, speed_try))
                if flag:
                    # 选取最接近原始目标的动作组合（以欧氏距离衡量）
                    if best_action is None:
                        best_action = (steer_try, speed_try, ego, rotate_occ)
                    else:
                        old_dist = self.action_dist(try_action=best_action[:2], ref_action=(steer, target_speed))
                        new_dist = self.action_dist(try_action=(steer_try, speed_try), ref_action=(steer, target_speed))
                        # old_dist = np.linalg.norm(np.array(best_action[:2]) - np.array([steer, target_speed]))
                        # new_dist = np.linalg.norm(np.array([steer_try, speed_try]) - np.array([steer, target_speed]))
                        if new_dist < old_dist:
                            best_action = (steer_try, speed_try, ego, rotate_occ)

        if best_action is not None:
            return np.array([best_action[0], best_action[1]]), best_action[2], best_action[3]

        # 最终保底策略（死锁保护）
        return np.array([steer, 0.0]), ego, rotate_occ




        # if target_speed >= 0:
        #     safe_speed = math.floor(safe * 10) / 10.0
        # else:
        #     safe_speed = math.ceil(safe * 10) / 10.0

        # candidate_safe_speed = -np.sign(target_speed) * 0.1 if abs(safe_speed) < 1e-4 else safe_speed
        # safety_flag, _, _ = self.action_safety((steer, candidate_safe_speed))
        #
        # # cnt = 0
        # while not safety_flag:
        #     candidate_safe_speed /= 2
        #     safety_flag, _, _ = self.action_safety((steer, candidate_safe_speed))
        #
        #     # cnt += 1
        #     if candidate_safe_speed < 0.01:
        #         break

        # candidate_safe_speed = -np.sign(target_speed) * 0.5 if abs(safe_speed) < 1e-4 else safe_speed
        # safety_flag, _, _ = self.action_safety((steer, candidate_safe_speed))
        #
        # if abs(steer) > 0.3:
        #     candidate_safe_steer = [0, 0.4, -0.4, 0.2, -0.2]
        # else:
        #     candidate_safe_steer = [-np.sign(steer) * 0.4, 0, np.sign(steer) * 0.4, -np.sign(steer) * 0.2, np.sign(steer) * 0.2]
        #
        # candidate_safe_speed = [-np.sign(target_speed) * 2, -np.sign(target_speed) * 1, -np.sign(target_speed) * 0.3, np.sign(target_speed) * 2, np.sign(target_speed) * 1, np.sign(target_speed) * 0.3]
        #
        # # cnt = 0
        #
        # if not safety_flag:
        #     for steer_item in candidate_safe_steer:
        #         for speed_item in candidate_safe_speed:
        #             safety_flag, _, _ = self.action_safety((steer_item, speed_item))
        #
        #             if safety_flag:
        #                 action_final = np.array([steer_item, speed_item])
        #                 break
        #
        #         if safety_flag:
        #             break
        #
        #     if not safety_flag:
        #         action_final = np.array([steer, 0])
        #
        # else:
        #     action_final = np.array([steer, safe_speed])



        # if not safety_flag:
        #     candidate_safe_steer = [-0.4, 0.4, 0, -0.1, 0.1, -0.2, 0.2]
        #     candidate_safe_speed = [-2, 0.2, -1, 0.1, 1, -0.1, 2, -0.2]
        #
        #     for steer_item in candidate_safe_steer:
        #         for speed_item in candidate_safe_speed:
        #             safety_flag, _, _ = self.action_safety((steer_item, speed_item))
        #
        #             if safety_flag:
        #                 action_final = np.array([steer_item, speed_item])
        #                 break
        #
        #         if safety_flag:
        #             break
        #
        #     if not safety_flag:
        #         action_final = np.array([steer, 0])
        #
        #
        #     # safety_flag, _, _ = self.action_safety((candidate_safe_steer, candidate_safe_speed))
        #     # while not safety_flag:
        #     #
        #     #     if cnt % 2 == 0:
        #     #         candidate_safe_steer /= 2.0
        #     #     else:
        #     #         candidate_safe_speed /= 2.0
        #     #
        #     #     safety_flag, _, _ = self.action_safety((steer, candidate_safe_speed))
        #     #
        #     #     if candidate_safe_speed < 0.05:
        #     #         break
        #     #
        #     #     cnt += 1
        #     # steer = candidate_safe_steer
        #
        # else:
        #     safe_speed = candidate_safe_speed if safety_flag else safe_speed
        #     action_final = np.array([steer, safe_speed])

        # safe_speed = candidate_safe_speed if safety_flag else safe_speed

        # action_final = np.array([steer, safe_speed])

        # safe_speed = safe_list[-2] if len(safe_list) > 1 else safe_list[-1]

        # return action_final, ego, rotate_occ


    def action_safety(self, action):
        rotate_occ_image = self.get_rotate_occ_image(action)

        kernel_size = 5
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        rotate_occ_image = cv2.erode(rotate_occ_image, kernel, iterations=1)


        # 确保两张图像是numpy数组且大小相同
        if not isinstance(rotate_occ_image, np.ndarray) or not isinstance(self.ego_image_edge_dia, np.ndarray):
            raise ValueError("输入必须是numpy数组")
        if rotate_occ_image.shape != self.ego_image_edge_dia.shape:
            raise ValueError("两张图像大小必须相同")

        coords = np.column_stack(np.where(self.ego_image_edge_dia == 255))

        for y, x in coords:
            if rotate_occ_image[y, x] == 0:
                return False, self.ego_image_edge_dia, rotate_occ_image

        return True, self.ego_image_edge_dia, rotate_occ_image


def revised_action_func(agent_config: AgentConfig, action_config: ActionConfig, occ_map_near_field, action, env_obj=None):

    if agent_config.use_gt2revise_action == True and env_obj is not None:
        occ_image_near = env_obj.occ_cv_image_near[..., 0]
    elif not agent_config.use_gt2revise_action:
        predict_occ_image_near = torch.argmax(occ_map_near_field[0:1, 0:2], dim=1).cpu().numpy().squeeze() * 255
        occ_image_near = predict_occ_image_near.astype(np.uint8)
    else:
        raise print("Don't support revised action configuration!")

    gt_ego_image_near = get_ego_image_utils(vehicle_cfg=agent_config.vehicle, bev_image_size=agent_config.bev.bev_image_size_near, bev_resolution=agent_config.bev.bev_resolution_near)[..., 0]
    # predict_ego_image_near = torch.argmax(occ_map_near_field[0:1, 1:], dim=1).cpu().numpy().squeeze() * 255
    # pred_ego_image_near = predict_ego_image_near.astype(np.uint8)
    # revise_action_obj = ReviseAction(pred_occ_image_near, pred_ego_image_near)

    revise_action_obj = ReviseAction(agent_config, action_config, occ_image_near, gt_ego_image_near)

    revised_action, ego, rotaed_occ = revise_action_obj.get_safety_action(action)

    # if not np.array_equal(action, revised_action):
    #     print("raw action: ", action)
    #     print("revised action: ", revised_action)
    #     print("----------------")

    return revised_action