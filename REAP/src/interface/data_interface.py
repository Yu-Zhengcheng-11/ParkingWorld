import threading
from datetime import datetime

import cv2
import copy
import time
import signal
import numpy as np
import os
import torch
import sys


from src.config.configs import AgentConfig


class DataInterface:
    def __init__(self, agent_cfg: AgentConfig, val_save_video=False, val_show_cv_image=False):
        self.agent_cfg = agent_cfg

        self.val_save_video = val_save_video
        self.val_show_cv_image = val_show_cv_image

        self.visualization_target_gt_image = None
        self.visualization_input_target_heatmap = None
        self.target_gt_image = None
        self.gs_images = None
        self.predict_psd_image = None
        self.global_bev_map = None

        self.visualization_gs_images = None
        self.visualization_individual_gs_images = None
        self.visualization_occ_gt = None
        self.visualization_occ_predict = None
        self.visualization_predict_psd_image = None
        self.visualization_global_bev_map = None
        self.free_space_box = None

        self.visualization_occ_near_gt = None
        self.visualization_occ_near_predict = None

        self.visualization_gt_psd_image = None
        self.visualization_gt_free_space_map = None

        self.visualization_predict_free_space_map = None

        self.predict_target_map = None
        self.visualization_predict_target_map = None

        self.visualization_predict_trajectory_map = None

        self.action = None

        self.visualization_gt_compose_map = None
        self.visualization_predict_compose_map = None

        self.visualization_gt_compose_near_field_map = None

        if self.val_save_video or self.val_show_cv_image:

            if self.val_save_video:
                self.video_writer = None
                self.video_filename = None
                self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.frame_size = None

            signal.signal(signal.SIGINT, self.signal_handler)
            signal.signal(signal.SIGTERM, self.signal_handler)
            save_contents_thread = threading.Thread(target=self.save_contents)
            save_contents_thread.daemon = True  # 设置为守护线程，这样主线程结束时它也会结束
            save_contents_thread.start()


    def set_gs_images(self, gs_images, camera_list):
        self.gs_images = gs_images

        if self.gs_images is not None:
            gs_image_parser, separated_images_dict = self._parser_gs_images(gs_images, camera_list)
            self.visualization_gs_images = gs_image_parser
            self.visualization_individual_gs_images = separated_images_dict

    def set_gt_occ_image(self, occ_gt):
        self.visualization_occ_gt = occ_gt

    def set_gt_occ_near_image(self, occ_gt_near):
        self.visualization_occ_near_gt = occ_gt_near

    def set_free_space_box(self, free_space_box):
        self.free_space_box = free_space_box

    def set_predict_occ_image(self, pred_occ_2d):
        self.visualization_occ_predict = self._parser_predict_occ_image(pred_occ_2d)

    def set_predict_occ_near_image(self, pred_occ_near_2d):
        self.visualization_occ_near_predict = self._parser_predict_occ_near_image(pred_occ_near_2d)

    def set_gt_psd_image(self, psd_image):
        self.visualization_gt_psd_image = psd_image

    def set_gt_free_space_map(self, free_space_map):
        self.visualization_gt_free_space_map = free_space_map

    def set_predict_free_space_map(self, free_space_map):
        self.visualization_predict_free_space_map = free_space_map

    def set_predict_psd_image(self, pred_psd_2d):
        self.predict_psd_image = pred_psd_2d
        self.visualization_predict_psd_image = self._parser_predict_psd_image(pred_psd_2d)

    def set_predict_target_map(self, predict_target_map):
        self.predict_target_map = predict_target_map
        self.visualization_predict_target_map = self._parser_predict_psd_image(self.predict_target_map)

    def set_predict_trajectory_map(self, predict_trajectory_map):
        self.visualization_predict_trajectory_map = predict_trajectory_map

    def set_predicted_actions(self, action):
        self.action = action.tolist()

    def set_predict_compose_map(self, compose_map):
        self.visualization_predict_compose_map = compose_map

    def set_gt_compose_map(self, compose_map):
        self.visualization_gt_compose_map = compose_map


    def set_gt_compose_near_field_map(self, compose_near_field_map):
        self.visualization_gt_compose_near_field_map = compose_near_field_map

    def set_gt_target_image_vis(self, target_gt_image_vis):
        self.visualization_target_gt_image = target_gt_image_vis

    def set_gt_target_image(self, target_gt_image):
        self.target_gt_image = target_gt_image

    def set_input_target_heatmap(self, input_target_heatmap):
        self.visualization_input_target_heatmap = input_target_heatmap

    def set_global_bev_map(self, global_bev_map):
        self.global_bev_map = global_bev_map

        self.visualization_global_bev_map = self.global_bev_map

    def get_gs_images(self):
        return self.gs_images

    def get_separate_gs_images_dict(self, camera_list):
        gs_images = self.get_gs_images()
        height, total_width = gs_images.shape[:2]
        single_width = total_width // len(camera_list)

        separated_images_dict = {}
        for index, image_name in enumerate(camera_list):
            sub_image = gs_images[:, index * single_width: (index + 1) * single_width]
            separated_images_dict[image_name] = sub_image
        return separated_images_dict

    def get_global_bev_map(self):
        return self.global_bev_map

    def get_vis_gs_images(self):
        return self.visualization_gs_images

    def get_individual_gs_images(self):
        return self.visualization_individual_gs_images

    def get_vis_gt_occ_image(self):
        return self.visualization_occ_gt

    def get_vis_gt_occ_near_image(self):
        return self.visualization_occ_near_gt

    def get_free_space_box(self):
        return self.free_space_box

    def get_vis_gt_psd_image(self):
        return self.visualization_gt_psd_image

    def get_vis_gt_free_space_map(self):
        return self.visualization_gt_free_space_map

    def get_vis_predict_free_space_map(self):
        return self.visualization_predict_free_space_map

    def get_vis_gt_target_image(self):
        return self.visualization_target_gt_image

    def get_gt_target_image(self):
        return self.target_gt_image

    def get_vis_input_target_heatmap(self):
        return self.visualization_input_target_heatmap

    def get_vis_predict_occ_image(self):
        return self.visualization_occ_predict

    def get_vis_predict_occ_near_image(self):
        return self.visualization_occ_near_predict

    def get_vis_predict_psd_image(self):
        return self.visualization_predict_psd_image

    def get_vis_predict_target_image(self):
        return self.visualization_predict_target_map

    def get_vis_predict_trajectory_map(self):
        return self.visualization_predict_trajectory_map

    def get_predicted_actions(self):
        return self.action

    def get_vis_gt_compose_map(self):
        return self.visualization_gt_compose_map

    def get_vis_gt_compose_near_field_map(self):
        return self.visualization_gt_compose_near_field_map

    def get_vis_predict_compose_map(self):
        return self.visualization_predict_compose_map

    def get_vis_global_bev_map(self):
        return self.visualization_global_bev_map

    def parser_free_space_map(self, center_view):
        bev_image_size = self.agent_cfg.bev.bev_image_size

        x_list = np.clip(np.round(bev_image_size / 2 + (center_view * np.cos(self.agent_cfg.bev.freespace_ray_angle_list)) / self.agent_cfg.bev.bev_resolution).astype(int), 0,
                bev_image_size - 1)
        y_list = np.clip(np.round(bev_image_size / 2 + (center_view * np.sin(self.agent_cfg.bev.freespace_ray_angle_list)) / self.agent_cfg.bev.bev_resolution).astype(int), 0,
                bev_image_size - 1)
        points = list(zip(x_list, y_list))
        points = np.array(points, dtype=np.int32)
        image_height, image_width = bev_image_size, bev_image_size
        free_space_map = np.zeros((image_height, image_width, 3), dtype=np.uint8)  # 黑色背景
        # cv2.polylines(image, [points], isClosed=True, color=(0, 255, 0), thickness=2)
        cv2.fillPoly(free_space_map, [points], color=(255, 255, 255))
        return free_space_map


    def _parser_gs_images(self, gs_images_cv, camera_list):
        def label_image(images_dict, label, font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=1, font_color=(255, 255, 255),
                        font_thickness=2):
            image_new = copy.deepcopy(images_dict[label])
            text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]
            text_x = (image_new.shape[1] - text_size[0]) // 2
            text_y = text_size[1] + 10
            cv2.putText(image_new, label, (text_x, text_y), font, font_scale, font_color, font_thickness, cv2.LINE_AA)
            return image_new

        if gs_images_cv is None:
            return None

        height, total_width = gs_images_cv.shape[:2]
        single_width = total_width // len(camera_list)

        separated_images_dict = {}
        for index, image_name in enumerate(camera_list):
            sub_image = gs_images_cv[:, index * single_width: (index + 1) * single_width]
            separated_images_dict[image_name] = sub_image

        gap_width = 10
        gap = np.ones((height, gap_width, 3), dtype=np.uint8) * 255
        if len(camera_list) == 6:
            row1 = cv2.hconcat([label_image(separated_images_dict, "CAM_FRONT_LEFT"), gap,
                                label_image(separated_images_dict, "CAM_FRONT"), gap,
                                label_image(separated_images_dict, "CAM_FRONT_RIGHT")])
            row2 = cv2.hconcat([label_image(separated_images_dict, "CAM_BACK_LEFT"), gap,
                                label_image(separated_images_dict, "CAM_BACK"), gap,
                                label_image(separated_images_dict, "CAM_BACK_RIGHT")])
        elif len(camera_list) == 4:
            row1 = cv2.hconcat([label_image(separated_images_dict, "CAM_FRONT"), gap,
                                label_image(separated_images_dict, "CAM_BACK"), gap])
            row2 = cv2.hconcat([label_image(separated_images_dict, "CAM_LEFT"), gap,
                                label_image(separated_images_dict, "CAM_RIGHT"), gap])
        row_gap = np.ones((gap_width, row1.shape[1], 3), dtype=np.uint8) * 255
        final_image = cv2.vconcat([row1, row_gap, row2])
        return final_image, separated_images_dict


    def _parser_predict_occ_image(self, pred_occ_2d):
        predict_bev_image = None
        # if pred_occ_2d is not None:
        #     predict_bev_image = torch.argmax(pred_occ_2d[0:1], dim=1).cpu().numpy().squeeze() * 255
        #     predict_bev_image = predict_bev_image.astype(np.uint8)
        #     predict_bev_image = cv2.cvtColor(predict_bev_image, cv2.COLOR_GRAY2BGR)
        predict_occ_image = None
        if pred_occ_2d is not None:
            predict_occ_image = np.clip(pred_occ_2d.cpu().numpy().squeeze(), 0, 1) * 255
            predict_occ_image = predict_occ_image.astype(np.uint8)
            predict_occ_image = cv2.cvtColor(predict_occ_image, cv2.COLOR_GRAY2BGR)

        return predict_occ_image

    def _parser_predict_occ_near_image(self, pred_occ_2d):
        predict_bev_image = None
        if pred_occ_2d is not None:
            try:
                predict_bev_image = torch.argmax(pred_occ_2d[0:1], dim=1).cpu().numpy().squeeze() * 127
            except:
                print()
            predict_bev_image = predict_bev_image.astype(np.uint8)
            predict_bev_image = cv2.cvtColor(predict_bev_image, cv2.COLOR_GRAY2BGR)
        return predict_bev_image

    def _parser_predict_psd_image(self, pred_psd_2d):
        predict_psd_image = None
        if pred_psd_2d is not None:
            predict_psd_image = np.clip(pred_psd_2d.cpu().numpy().squeeze(), 0, 1) * 255
            predict_psd_image = predict_psd_image.astype(np.uint8)
            predict_psd_image = cv2.cvtColor(predict_psd_image, cv2.COLOR_GRAY2BGR)
        return predict_psd_image


    def convert_target_color(self, target_heatmap):
        white_lower = np.array([200, 200, 200])
        white_upper = np.array([255, 255, 255])

        mask = cv2.inRange(target_heatmap, white_lower, white_upper)
        non_white_mask = cv2.bitwise_not(mask)

        red_color = np.array([0, 0, 255])

        # 使用掩码将非白色区域变为红色
        result_image = target_heatmap.copy()
        result_image[non_white_mask != 0] = red_color
        return result_image

    def merge_slots_and_target(self, slots_img, target_img, alpha=0.7):
        # 定义alpha值（透明度）

        # 将图像转换为浮点数类型，以便进行数值计算
        img1 = slots_img.astype(float)
        img2 = target_img.astype(float)

        # 计算合成图像
        result_image = cv2.addWeighted(img1, alpha, img2, 1 - alpha, 0)

        # 将结果图像转换回uint8类型
        result_image = result_image.astype(np.uint8)

        return result_image

    def get_all_contents(self):
        gap_size = 10
        labels = {
            'visualization_gs_images': "GS Images",
            'global_bev_gt_resized': "Global BEV Map",
            'slots_with_target_predict_resized': "Predicted Slots",
            'target_predict_resized': "Predicted Target",
            'occ_predict_resized': "Predicted OCC"
        }

        # 调试：检查哪些数据缺失
        missing_data = []
        if self.visualization_gs_images is None:
            missing_data.append("visualization_gs_images")
        if self.visualization_occ_predict is None:
            missing_data.append("visualization_occ_predict")
        if self.visualization_global_bev_map is None:
            missing_data.append("visualization_global_bev_map")
        if self.visualization_predict_psd_image is None:
            missing_data.append("visualization_predict_psd_image")
        if self.visualization_predict_target_map is None:
            missing_data.append("visualization_predict_target_map")
        if self.visualization_target_gt_image is None:
            missing_data.append("visualization_target_gt_image")
        
        if missing_data:
            # 只在第一次打印调试信息
            if not hasattr(self, '_debug_printed'):
                print(f"[可视化调试] 缺失的数据: {missing_data}")
                self._debug_printed = True
            return None

        if (self.visualization_gs_images is not None and
                # self.visualization_occ_gt is not None and
                self.visualization_occ_predict is not None and
                self.visualization_global_bev_map is not None and
                self.visualization_predict_psd_image is not None and
                self.visualization_predict_target_map is not None and
                self.visualization_target_gt_image is not None
        ):
            # Resize visualization_gs_images to width=750, height proportional
            h, w = self.visualization_gs_images.shape[:2]
            new_w = 750 + 2 * gap_size
            new_h = int(h * (new_w / w))
            resized_gs_images = cv2.resize(self.visualization_gs_images, (new_w, new_h))

            # Ensure visualization_global_bev_map has size 500x500
            global_bev_gt_resized = cv2.resize(self.visualization_global_bev_map, (500 + gap_size, 500 + gap_size))

            # Resize visualization_occ_gt and visualization_occ_predict to 250x250
            # occ_gt_resized = cv2.resize(self.visualization_occ_gt, (250, 250))
            # slots_predict_resized = cv2.resize(self.visualization_predict_psd_image, (250, 250))

            slots_with_target = self.merge_slots_and_target(self.visualization_predict_psd_image,
                                               self.convert_target_color(self.visualization_predict_target_map))
            slots_with_target_predict_resized = cv2.resize(slots_with_target, (250, 250))
            horizontal_gap = np.ones((gap_size, 250, 3), dtype=np.uint8) * 128
            occ_predict_resized = cv2.resize(self.visualization_occ_predict, (250, 250)) if \
                self.visualization_occ_predict is not None else np.zeros((250, 250, 3), dtype=np.uint8)

            vertical_gap = np.ones((500 + gap_size, gap_size, 3), dtype=np.uint8) * 128

            global_bev_gt_resized = self._add_label(global_bev_gt_resized, labels['global_bev_gt_resized'])
            slots_with_target_predict_resized = self._add_label(slots_with_target_predict_resized, labels['slots_with_target_predict_resized'])
            occ_predict_resized = self._add_label(occ_predict_resized, labels['occ_predict_resized'])

            # Concatenate images in the first row
            first_row = cv2.hconcat([resized_gs_images])

            # Concatenate images in the second row
            second_row_left = global_bev_gt_resized
            second_row_right = cv2.vconcat([slots_with_target_predict_resized, horizontal_gap, occ_predict_resized])
            second_row = cv2.hconcat([second_row_left, vertical_gap, second_row_right])

            target_height = first_row.shape[0]
            current_height, current_width = second_row.shape[0], second_row.shape[1]
            aspect_ratio = target_height / current_height
            target_width = int(current_width * aspect_ratio)

            resized_second_row = cv2.resize(second_row, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

            # Add horizontal gap between rows
            horizontal_gap_between_rows = np.ones((max(first_row.shape[0], resized_second_row.shape[0]), gap_size, 3),
                                                  dtype=np.uint8) * 128

            # Concatenate all rows
            final_image = cv2.hconcat([first_row, horizontal_gap_between_rows, resized_second_row])

            final_image = cv2.resize(final_image, (int(0.6 * final_image.shape[1]), int(0.6 * final_image.shape[0])))
            return final_image
        else:
            return None

    def _add_label(self, image, label_text):
        if image is None:
            return None
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        font_color = (0, 0, 256)
        font_thickness = 2

        text_size = cv2.getTextSize(label_text, font, font_scale, font_thickness)[0]
        text_x = (image.shape[1] - text_size[0]) // 2
        text_y = text_size[1] + 5
        labeled_image = image.copy()
        cv2.putText(labeled_image, label_text, (text_x, text_y), font, font_scale, font_color, font_thickness,
                    cv2.LINE_AA)
        return labeled_image


    def save_contents(self):
        save_dir = os.path.join(self.agent_cfg.project_dir, "evaluation_ret")
        os.makedirs(save_dir, exist_ok=True)
        frame_count = 0
        while True:
            final_image = self.get_all_contents()
            if final_image is not None:
                frame_count += 1
                if frame_count == 1:
                    print("[可视化] OpenCV窗口已启动，显示可视化内容...")
                    print("[可视化] 按 'q' 键可以关闭窗口（但不会停止评估）")
                
                if self.val_show_cv_image:
                    cv2.imshow('Combined Visualization', final_image)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("[可视化] 用户按下了 'q' 键，关闭窗口")
                        break

                if self.val_save_video:
                    if self.video_writer is None:
                        self.frame_size = (final_image.shape[1], final_image.shape[0])
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        self.video_filename = os.path.join(save_dir, f"video_output_{timestamp}.mp4")

                        self.video_writer = cv2.VideoWriter(
                            self.video_filename, self.fourcc, 10, self.frame_size)  # 假设帧率为10fps

                    self.video_writer.write(final_image)
            else:
                # 如果数据还没准备好，等待一下
                if frame_count == 0 and not hasattr(self, '_waiting_printed'):
                    print("[可视化] 等待可视化数据准备...")
                    self._waiting_printed = True

            time.sleep(0.1)

    def signal_handler(self, sig, frame):
        print('You pressed Ctrl+C or program terminated!')
        self.cleanup()
        sys.exit(0)

    def cleanup(self):
        if self.video_writer is not None:
            self.video_writer.release()  # 确保视频文件被正确关闭
            print(f"Video saved as {self.video_filename}")
        cv2.destroyAllWindows()  # 关闭所有OpenCV窗口