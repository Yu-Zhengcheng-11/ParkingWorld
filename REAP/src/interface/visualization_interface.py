import threading

import cv2

import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image

import signal

import sys

import numpy as np

# sys.path.append(SIMULATOR_PROGRAM_PEOJECT)

from src.interface.data_interface import DataInterface
from src.config.config_utils import BEVConfig, VehicleConfig

from src.reap_utils.image_utils import ImageItem, ComposeImage

class Visualization:
    def __init__(self, vehicle_cfg: VehicleConfig, bev_cfg: BEVConfig, camera_list, data_interface_obj: DataInterface):
        self.vehicle_cfg = vehicle_cfg
        self.bev_cfg = bev_cfg
        self.camera_list = camera_list

        rospy.init_node('non_ros_visualization_node', anonymous=True)
        self.bridge = CvBridge()
        self.threads = []
        self.gs_images = None
        self.bev_image = None
        self.predict_bev_image_raw = None
        self.global_bev_map = None

        self.data_interface_obj = data_interface_obj

        # 设置 Ctrl+C 信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        self.running = True

        # # 图像线程
        # self.gs_show_publisher = rospy.Publisher(f"/all", Image, queue_size=5)
        # gs_show_thread = threading.Thread(target=self.gs_show_publisher_thread)
        # self.threads.append(gs_show_thread)

        # # 独立图像线程
        # self.individual_gs_show_publisher = {}
        # for camera_tag in self.camera_list:
        #     # self.individual_gs_show_publisher[camera_tag] = rospy.Publisher(f"/{camera_tag}", CompressedImage, queue_size=5)
        #     self.individual_gs_show_publisher[camera_tag] = rospy.Publisher(f"/{camera_tag}", Image, queue_size=5)
        # individual_gs_show_thread = threading.Thread(target=self.individual_gs_show_publisher_thread)
        # self.threads.append(individual_gs_show_thread)

        # occ线程
        self.grid_publisher = rospy.Publisher(f"/grid_bev", Image, queue_size=5)
        grid_thread = threading.Thread(target=self.grid_publisher_thread)
        self.threads.append(grid_thread)

        # Predict occ线程
        self.predict_occ_publisher = rospy.Publisher(f"/grid_bev_predict", Image, queue_size=1)
        predict_occ_thread = threading.Thread(target=self.predict_occ_publisher_thread)
        self.threads.append(predict_occ_thread)

        # Predict occ near线程
        self.predict_occ_near_publisher = rospy.Publisher(f"/grid_occ_near_predict", Image, queue_size=1)
        predict_occ_near_thread = threading.Thread(target=self.predict_occ_near_publisher_thread)
        self.threads.append(predict_occ_near_thread)

        # Concat occ线程
        self.concat_occ_publisher = rospy.Publisher(f"/concat_occ", Image, queue_size=1)
        concat_occ_thread = threading.Thread(target=self.concat_occ_publisher_thread)
        self.threads.append(concat_occ_thread)

        # Concat occ near field 线程
        self.concat_occ_near_field_publisher = rospy.Publisher(f"/concat_occ_near_field", Image, queue_size=1)
        concat_occ_near_field_thread = threading.Thread(target=self.concat_occ_near_field_publisher_thread)
        self.threads.append(concat_occ_near_field_thread)

        # # psd线程
        # self.psd_publisher = rospy.Publisher(f"/psd", Image, queue_size=5)
        # psd_thread = threading.Thread(target=self.psd_publisher_thread)
        # self.threads.append(psd_thread)

        # Predict PSD线程
        self.predict_psd_publisher = rospy.Publisher(f"/psd_predict", Image, queue_size=1)
        predict_psd_thread = threading.Thread(target=self.predict_psd_publisher_thread)
        self.threads.append(predict_psd_thread)

        # Concat psd线程
        self.concat_psd_publisher = rospy.Publisher(f"/concat_psd", Image, queue_size=1)
        concat_psd_thread = threading.Thread(target=self.concat_psd_publisher_thread)
        self.threads.append(concat_psd_thread)

        # Predict target线程
        self.predict_target_publisher = rospy.Publisher(f"/target_predict", Image, queue_size=5)
        predict_target_thread = threading.Thread(target=self.predict_target_publisher_thread)
        self.threads.append(predict_target_thread)

        # Concat target线程
        self.concat_target_publisher = rospy.Publisher(f"/concat_target", Image, queue_size=1)
        concat_target_thread = threading.Thread(target=self.concat_target_publisher_thread)
        self.threads.append(concat_target_thread)

        # GT compose线程
        self.gt_compose_publisher = rospy.Publisher(f"/gt_compose", Image, queue_size=1)
        gt_compose_thread = threading.Thread(target=self.gt_compose_publisher_thread)
        self.threads.append(gt_compose_thread)

        # GT compose near field线程
        self.gt_compose_near_field_publisher = rospy.Publisher(f"/gt_compose_nearfield", Image, queue_size=1)
        gt_compose_near_field_thread = threading.Thread(target=self.gt_compose_near_field_publisher_thread)
        self.threads.append(gt_compose_near_field_thread)

        # Predict compose线程
        self.predict_compose_publisher = rospy.Publisher(f"/predict_compose", Image, queue_size=1)
        predict_compose_thread = threading.Thread(target=self.predict_compose_publisher_thread)
        self.threads.append(predict_compose_thread)

        # # Global BEV线程
        # self.global_bev_publisher = rospy.Publisher(f"/global_bev_map", Image, queue_size=1)
        # global_beb_thread = threading.Thread(target=self.global_bev_map_publisher_thread)
        # self.threads.append(global_beb_thread)

        for thread in self.threads:
            thread.start()

    def _signal_handler(self, sig, frame):
        print('\nYou pressed Ctrl+C!')
        self.running = False
        rospy.signal_shutdown("Interrupt received")
        sys.exit(0)


    def get_image_msg(self, image, use_compressed=False, pose_timestamp=None):
        if use_compressed:
            img_msg = self.bridge.cv2_to_compressed_imgmsg(image)
        else:
            # try:
            img_msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
            # except:
            # img_msg = self.bridge.cv2_to_imgmsg(image)
        if pose_timestamp is not None:
            img_msg.header.stamp = pose_timestamp
        return img_msg

    # def gs_show_publisher_thread(self):
    #     rate = rospy.Rate(10)
    #     while not rospy.is_shutdown() and self.running:
    #         gs_image_show = self.data_interface_obj.get_vis_gs_images()
    #         if gs_image_show is not None:
    #             # self.val_save_dict["gs_images"] = gs_image_show
    #             gs_image_msg = self.get_image_msg(gs_image_show)
    #             self.gs_show_publisher.publish(gs_image_msg)
    #         rate.sleep()

    # def individual_gs_show_publisher_thread(self):
    #     rate = rospy.Rate(10)
    #     while not rospy.is_shutdown() and self.running:
    #         individual_gs_image_show = self.data_interface_obj.get_individual_gs_images()
    #         if individual_gs_image_show is not None:
    #             for camera_tag in self.camera_list:
    #                 # gs_image_msg = self.get_image_msg(individual_gs_image_show[camera_tag], use_compressed=True)
    #                 gs_image_msg = self.get_image_msg(individual_gs_image_show[camera_tag], use_compressed=False)
    #                 self.individual_gs_show_publisher[camera_tag].publish(gs_image_msg)
    #         rate.sleep()


    def grid_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            bev_image_gt = self.data_interface_obj.get_vis_gt_occ_image()
            if bev_image_gt is not None:
                # self.val_save_dict["grid_gt"] = self.bev_image
                bev_img_msg = self.bridge.cv2_to_imgmsg(bev_image_gt, encoding="bgr8")
                self.grid_publisher.publish(bev_img_msg)
            rate.sleep()

    def predict_occ_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predit_bev_image = self.data_interface_obj.get_vis_predict_occ_image()
            if predit_bev_image is not None:
                # self.val_save_dict["grid_pred"] = predit_bev_image
                ret = self.get_image_msg(predit_bev_image)
                self.predict_occ_publisher.publish(ret)
            rate.sleep()

    def predict_occ_near_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predict_occ_near_image = self.data_interface_obj.get_vis_predict_occ_near_image()
            if predict_occ_near_image is not None:
                ret = self.get_image_msg(predict_occ_near_image)
                self.predict_occ_near_publisher.publish(ret)
            rate.sleep()

    def concat_occ_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            bev_image_gt = self.data_interface_obj.get_vis_gt_occ_image()
            predit_bev_image = self.data_interface_obj.get_vis_predict_occ_image()

            if bev_image_gt is not None and predit_bev_image is not None:
                separator_width = 10  # 隔离条的宽度
                separator_color = (0, 0, 255)  # 隔离条的颜色 (B, G, R)
                separator = np.full((predit_bev_image.shape[0], separator_width, 3), separator_color, dtype=np.uint8)

                ret = self.get_image_msg(cv2.hconcat([bev_image_gt, separator, predit_bev_image]))

                self.concat_occ_publisher.publish(ret)
            rate.sleep()

    def concat_occ_near_field_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            # occ_near_field_image_gt = self.data_interface_obj.get_vis_gt_occ_near_image()
            occ_near_field_image_gt = self.data_interface_obj.get_vis_gt_compose_near_field_map()

            predict_occ_near_field_iamge = self.data_interface_obj.get_vis_predict_occ_near_image()
            if occ_near_field_image_gt is not None and predict_occ_near_field_iamge is not None:
                separator_width = 10
                separator_color = (0, 0, 255)
                separator = np.full((predict_occ_near_field_iamge.shape[0], separator_width, 3), separator_color, dtype=np.uint8)
                ret = self.get_image_msg(cv2.hconcat([occ_near_field_image_gt, separator, predict_occ_near_field_iamge]))

                self.concat_occ_near_field_publisher.publish(ret)
            rate.sleep()

    # def psd_publisher_thread(self):
    #     rate = rospy.Rate(10)
    #     while not rospy.is_shutdown() and self.running:
    #         psd_image_gt = self.data_interface_obj.get_vis_gt_psd_image()
    #         if psd_image_gt is not None:
    #             psd_img_msg = self.bridge.cv2_to_imgmsg(psd_image_gt, encoding="bgr8")
    #             self.psd_publisher.publish(psd_img_msg)
    #         rate.sleep()

    def predict_psd_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predict_psd_image = self.data_interface_obj.get_vis_predict_psd_image()
            if predict_psd_image is not None:
                self.predict_psd_publisher.publish(self.get_image_msg(predict_psd_image))
            rate.sleep()

    def concat_psd_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            psd_image_gt = self.data_interface_obj.get_vis_gt_psd_image()
            predict_psd_image = self.data_interface_obj.get_vis_predict_psd_image()

            if psd_image_gt is not None and predict_psd_image is not None:
                separator_width = 10  # 隔离条的宽度
                separator_color = (0, 0, 255)  # 隔离条的颜色 (B, G, R)
                separator = np.full((predict_psd_image.shape[0], separator_width, 3), separator_color, dtype=np.uint8)
                ret = self.get_image_msg(cv2.hconcat([psd_image_gt, separator, predict_psd_image]))

                self.concat_psd_publisher.publish(ret)
            rate.sleep()

    def predict_target_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predict_target_image = self.data_interface_obj.get_vis_predict_target_image()
            if predict_target_image is not None:
                self.predict_target_publisher.publish(self.get_image_msg(predict_target_image))
            rate.sleep()

    def concat_target_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predict_target_image = self.data_interface_obj.get_vis_predict_target_image()
            gt_target_image = self.data_interface_obj.get_vis_gt_target_image()
            input_target_heatmap = self.data_interface_obj.get_vis_input_target_heatmap()

            if predict_target_image is not None and gt_target_image is not None and input_target_heatmap is not None:
                target_info = {
                    "predict": ImageItem(tag="predict", color="raw", weight=0.3,
                                         image_raw=predict_target_image),
                    "gt": ImageItem(tag="gt", color="green", weight=0.3,
                                    image_raw=gt_target_image),
                    "input": ImageItem(tag="input", color="red", weight=0.3,
                                       image_raw=input_target_heatmap)
                }
                gt_compose_obj = ComposeImage(self.vehicle_cfg, target_info, bev_image_size = self.bev_cfg.bev_image_size, bev_resolution = self.bev_cfg.bev_resolution)
                ret = gt_compose_obj.composed_image
                self.concat_target_publisher.publish(self.get_image_msg(ret))
            rate.sleep()



    def gt_compose_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            gt_compose_image = self.data_interface_obj.get_vis_gt_compose_map()
            if gt_compose_image is not None:
                self.gt_compose_publisher.publish(self.get_image_msg(gt_compose_image))
            rate.sleep()

    def gt_compose_near_field_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            gt_compose_near_field_image = self.data_interface_obj.get_vis_gt_compose_near_field_map()
            if gt_compose_near_field_image is not None:
                self.gt_compose_near_field_publisher.publish(self.get_image_msg(gt_compose_near_field_image))
            rate.sleep()


    def predict_compose_publisher_thread(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown() and self.running:
            predict_compose_image = self.data_interface_obj.get_vis_predict_compose_map()
            if predict_compose_image is not None:
                self.predict_compose_publisher.publish(self.get_image_msg(predict_compose_image))
            rate.sleep()


    # def global_bev_map_publisher_thread(self):
    #     rate = rospy.Rate(10)
    #     while not rospy.is_shutdown() and self.running:
    #         global_bev_map = self.data_interface_obj.get_vis_global_bev_map()
    #         if global_bev_map is not None:
    #             # self.val_save_dict["global_map"] = global_bev_map
    #             global_bev_msg = self.get_image_msg(global_bev_map)
    #             self.global_bev_publisher.publish(global_bev_msg)
    #         rate.sleep()
