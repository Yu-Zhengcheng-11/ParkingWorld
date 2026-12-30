import numpy as np

from src.interface.data_interface import DataInterface
from src.config.config_utils import BEVConfig, VehicleConfig
from src.reap_utils.freespace_utils import FreeSpaceBase
from src.reap_utils.image_utils import ImageItem, ComposeImage

from src.env.env import Environment

import cv2


class InteractionManager:
    def __init__(self, vehicle_cfg: VehicleConfig, bev_cfg: BEVConfig, data_interface_obj: DataInterface):
        self.bev_cfg = bev_cfg
        self.vehicle_cfg = vehicle_cfg

        self.data_interface_obj = data_interface_obj

        self.predict_composed_color = {}
        self.gt_composed_color = {}
        self.gt_composed_color_near_field = {}

        # self.free_space_obj = FreeSpaceBase(self.bev_cfg.freespace_range)

    def interaction(self, perception_info, action=None, env_obj=None):

        occ_map, psd_map, target_map = perception_info["occ_decoder_map"], perception_info["psd_decoder_map"], perception_info["target_decoder_map"]


        if occ_map is not None:
            self.data_interface_obj.set_predict_occ_image(occ_map)
            self.predict_composed_color["occ"] = ImageItem(tag="occ", color="raw", weight=0.3, image_raw=self.data_interface_obj.get_vis_predict_occ_image())

        # if occ_map_near_field is not None:
        #     self.data_interface_obj.set_predict_occ_near_image(occ_map_near_field)


        if psd_map is not None:
            self.data_interface_obj.set_predict_psd_image(psd_map)
            self.predict_composed_color["psd"] = ImageItem(tag="psd", color="green", weight=0.3, image_raw=self.data_interface_obj.get_vis_predict_psd_image())

        if target_map is not None:
            self.data_interface_obj.set_predict_target_map(target_map)
            self.predict_composed_color["target"] = ImageItem(tag="target", color="red", weight=0.5, image_raw=self.data_interface_obj.get_vis_predict_target_image())

        if len(self.predict_composed_color) > 0:
            self.predict_composed_color["ego"] = ImageItem(tag="ego", color="raw", weight=0.3)
            predict_compose_obj = ComposeImage(self.vehicle_cfg, self.predict_composed_color, bev_image_size=self.bev_cfg.bev_image_size, bev_resolution=self.bev_cfg.bev_resolution)

            self.data_interface_obj.set_predict_compose_map(predict_compose_obj.composed_image)

        # 设置可视化所需的环境数据（用于OpenCV窗口显示）
        if env_obj is not None:
            # 设置全局 BEV 地图（如果不存在，创建一个占位符）
            if hasattr(env_obj, 'global_bev_map') and env_obj.global_bev_map is not None:
                self.data_interface_obj.set_global_bev_map(env_obj.global_bev_map)
            else:
                # 创建一个简单的占位符BEV地图
                import numpy as np
                placeholder_bev = np.ones((400, 400, 3), dtype=np.uint8) * 255
                self.data_interface_obj.set_global_bev_map(placeholder_bev)
            
            # 设置环视图像
            if hasattr(env_obj, 'gs_cv_images') and env_obj.gs_cv_images is not None:
                self.data_interface_obj.set_gs_images(env_obj.gs_cv_images, env_obj.env_cfg.simulator.camera_list)
            
            # 设置目标车位图像
            if hasattr(env_obj, 'target_cv_image') and env_obj.target_cv_image is not None:
                # 创建一个简单的target_gt_image用于可视化
                if len(env_obj.target_cv_image.shape) == 2:
                    target_gt_vis = cv2.cvtColor(env_obj.target_cv_image, cv2.COLOR_GRAY2BGR)
                else:
                    target_gt_vis = env_obj.target_cv_image.copy()
                self.data_interface_obj.set_gt_target_image_vis(target_gt_vis)
            else:
                # 创建一个占位符目标图像
                import numpy as np
                placeholder_target = np.zeros((400, 400, 3), dtype=np.uint8)
                self.data_interface_obj.set_gt_target_image_vis(placeholder_target)


        # if free_space_pred is not None:
        #     free_space_pred_np = self.free_space_obj.free_space_de_norm(free_space_pred.squeeze().cpu().numpy())
        #     freespace_map_pred = self.data_interface_obj.parser_free_space_map(free_space_pred_np)
        #     self.data_interface_obj.set_predict_free_space_map(freespace_map_pred)
        #
        #     self.predict_composed_color["free_space"] = ImageItem(tag="free_space", color="blue", weight=0.2,
        #                                                      image_raw=255 - self.data_interface_obj.get_vis_predict_free_space_map())

        # if action is not None:
        #     self.data_interface_obj.set_predicted_actions(action)
        #     if env_obj is not None:
        #         trajectory_pred = env_obj.get_predicted_trajectory_image(action)
        #         if trajectory_pred is not None:
        #             self.data_interface_obj.set_predict_trajectory_map(trajectory_pred)
        #             self.predict_composed_color["trajectory"] = ImageItem(tag="trajectory", color="raw", weight=0.4, image_raw=self.data_interface_obj.get_vis_predict_trajectory_map())


        # if env_obj is not None:
        #     # if env_obj.screen is not None:
        #     #     self.data_interface_obj.set_global_bev_map(env_obj.screen)
        #     if env_obj.global_bev_map is not None:
        #         self.data_interface_obj.set_global_bev_map(env_obj.global_bev_map)
        #     if env_obj.gs_cv_images is not None:
        #         self.data_interface_obj.set_gs_images(env_obj.gs_cv_images, env_obj.env_cfg.simulator.camera_list)
        #     if env_obj.occ_cv_image is not None:
        #         self.data_interface_obj.set_gt_occ_image(env_obj.occ_cv_image)
        #         self.gt_composed_color["occ"] = ImageItem(tag="occ", color="raw", weight=0.3,
        #                                                   image_raw=self.data_interface_obj.get_vis_gt_occ_image())
        #     if env_obj.psd_cv_image is not None:
        #         self.data_interface_obj.set_gt_psd_image(env_obj.psd_cv_image)
        #         self.gt_composed_color["psd"] = ImageItem(tag="psd", color="green", weight=0.3,
        #                                                    image_raw=self.data_interface_obj.get_vis_gt_psd_image())
        #
        #     if env_obj.occ_cv_image_near is not None:
        #         self.data_interface_obj.set_gt_occ_near_image(env_obj.occ_cv_image_near)
        #         self.gt_composed_color_near_field["occ_near"] = ImageItem(tag="occ_near", color="raw", weight=0.7,
        #                                                                   image_raw=self.data_interface_obj.get_vis_gt_occ_near_image())
        #
        #     # if env_obj.free_space_box is not None:
        #     #     self.data_interface_obj.set_free_space_box(env_obj.free_space_box)
        #     #
        #     #     freespace_map_gt = self.data_interface_obj.parser_free_space_map(env_obj.free_space_box)
        #     #     self.data_interface_obj.set_gt_free_space_map(freespace_map_gt)
        #     #
        #     #     self.gt_composed_color["free_space"] = ImageItem(tag="free_space", color="blue", weight=0.2,
        #     #                                                image_raw=255 - self.data_interface_obj.get_vis_gt_free_space_map())
        #
        #     if env_obj.target_box_cv_image is not None:
        #         # target_input_cv_image = change_color(env_obj.target_input_cv_image, "red")
        #         # target_gt_cv_image = change_color(env_obj.target_gt_cv_image, "green")
        #         # merge_target = np.uint8(0.5 * np.minimum(env_obj.target_box_cv_image,
        #         #                           target_input_cv_image) + 0.5 * target_gt_cv_image)
        #
        #         target_gt = cv2.cvtColor(env_obj.target_gt_cv_image, cv2.COLOR_GRAY2BGR)
        #         target_gt_vis = np.uint8(0.5 * env_obj.target_box_cv_image + 0.5 * target_gt)
        #
        #         self.data_interface_obj.set_gt_target_image(target_gt)
        #         self.data_interface_obj.set_gt_target_image_vis(target_gt_vis)
        #         self.data_interface_obj.set_input_target_heatmap(env_obj.target_input_cv_image)
        #
        #         # target_input_cv_image = change_color(env_obj.target_input_cv_image, "red")
        #         # target_gt_cv_image = change_color(target_gt, "green")
        #         # merge_target = np.uint8(0.5 * target_input_cv_image + 0.5 * target_gt_cv_image)
        #
        #         self.gt_composed_color["target"] = ImageItem(tag="target", color="red", weight=0.8,
        #                                                           image_raw=self.data_interface_obj.get_vis_gt_target_image())
        #
        #     # if env_obj.free_space_map is not None:
        #     #     self.data_interface_obj.set_gt_free_space_map(env_obj.free_space_map)
        #     #     self.gt_composed_color["free_space"] = ImageItem(tag="free_space", color="blue", weight=0.2,
        #     #                                                image_raw=255 - self.data_interface_obj.get_vis_gt_free_space_map())
        #
        #     if len(self.gt_composed_color) > 0:
        #         self.gt_composed_color["ego"] = ImageItem(tag="ego", color="raw", weight=0.3)
        #         gt_compose_obj = ComposeImage(self.vehicle_cfg, self.gt_composed_color, bev_image_size=self.bev_cfg.bev_image_size, bev_resolution=self.bev_cfg.bev_resolution)
        #         self.data_interface_obj.set_gt_compose_map(gt_compose_obj.composed_image)
        #
        #     if len(self.gt_composed_color_near_field) > 0:
        #         self.gt_composed_color_near_field["ego"] = ImageItem(tag="ego", color="raw", weight=0.3)
        #         gt_compose_near_field_obj = ComposeImage(self.vehicle_cfg, self.gt_composed_color_near_field, bev_image_size = self.bev_cfg.bev_image_size_near, bev_resolution = self.bev_cfg.bev_resolution_near)
        #
        #         self.data_interface_obj.set_gt_compose_near_field_map(gt_compose_near_field_obj.composed_image)
        #
