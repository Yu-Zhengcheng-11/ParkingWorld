import numpy as np

from PIL import Image, ImageDraw

from src.config.config_utils import BEVConfig

from src.reap_utils.transformation_utils import TransformationUtils


class HeatmapUtils:
    def __init__(self, bev_cfg: BEVConfig):
        self.bev_cfg = bev_cfg
        self.trans_utils = TransformationUtils(bev_cfg=bev_cfg)

    def get_circle_target_heatmap(self, dest_pos, ego_pos, image_size=400, z_direction="down"):
        target_x, target_y = self.trans_utils.transform_point_world2img(dest_pos, ego_pos, z_direction=z_direction)
        heatmap = self._generate_point_gaussian_heatmap((target_x, target_y), image_size=image_size)
        return heatmap


    def generate_slot_gaussian_heatmap(self, img_psd, img_size, polygon):
        sigma_divide_ratio = self.bev_cfg.sigma_divide_ratio

        # 获取四边形的中心点
        centroid = np.mean(polygon[:-1], axis=0)
        cx, cy = int(centroid[0]), int(centroid[1])

        # 计算矩形的主方向和长宽
        coords = np.array(polygon)
        vec1 = coords[1] - coords[0]
        vec2 = coords[2] - coords[1]
        w = np.linalg.norm(vec1)
        h = np.linalg.norm(vec2)

        if w < h:  # 确保vec1对应的是长边
            vec1, vec2 = vec2, vec1
            w, h = h, w
        angle = np.arctan2(vec1[1], vec1[0])

        # 计算高斯分布的标准差，使其在边界处衰减到 3sigma
        sigma_x = w / sigma_divide_ratio
        sigma_y = h / sigma_divide_ratio

        # 创建一个坐标网格
        x = np.arange(0, img_size, 1)
        y = np.arange(0, img_size, 1)
        X, Y = np.meshgrid(x, y)

        X_shift = X - cx
        Y_shift = Y - cy
        X_rot =  X_shift * np.cos(angle) + Y_shift * np.sin(angle)
        Y_rot = -X_shift * np.sin(angle) + Y_shift * np.cos(angle)  # 修正负号问题


        # 计算 2D 高斯分布
        gauss = np.exp(-((X_rot ** 2) / (2 * sigma_x ** 2) + (Y_rot ** 2) / (2 * sigma_y ** 2)))
        gauss = 255 * (1 - (gauss / gauss.max()))  # 归一化到 0-255
        # 生成一个蒙版，只在四边形内部绘制高斯
        mask = Image.new("L", (img_size, img_size), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)
        heatmap = Image.fromarray(gauss.astype(np.uint8))
        img_psd.paste(heatmap, (0, 0), mask)

        return img_psd

    # def get_slot_target_heatmap_from_img_coor(self, img, img_coor_list):
    #     img_size, _ = img.size
    #     # img_coor_list.append(img_coor_list[0])
    #     img_psd_heatmap = self.generate_slot_gaussian_heatmap(img, img_size, img_coor_list)
    #     return img_psd_heatmap



    # def get_slot_target_heatmap(self, dest_linearring, ego_pos, image_size=400, z_direction="down"):
    #
    #     # transformed_slots = _transform_linearring_world2ego(dest_linearring, ego_pos)
    #     # pixel_coords_list = transform_linearring_ego2img(transformed_slots, z_direction=z_direction)
    #     pixel_coords_list = self.trans_utils.transform_linearring_world2img(dest_linearring, ego_pos, z_direction=z_direction)
    #
    #     img_psd_heatmap = Image.new("L", (image_size, image_size), "white")
    #     for pixel_coords in pixel_coords_list:
    #         img_psd_heatmap = self.generate_slot_gaussian_heatmap(img_psd_heatmap, image_size, pixel_coords)
    #
    #
    #     # # 归一化到像素坐标
    #     # if z_direction == "down":
    #     #     coeff = 1
    #     # elif z_direction == "up":
    #     #     coeff = -1
    #     # else:
    #     #     raise ValueError("Invalid z_direction")
    #     # for slot in transformed_slots:
    #     #     pixel_coords = [
    #     #         (
    #     #             image_size / 2 + int(x / pixel_size),
    #     #             image_size / 2 + coeff * int(y  / pixel_size)
    #     #         )
    #     #         for x, y in slot.coords
    #     #     ]
    #     #     img_psd_heatmap = generate_slot_gaussian_heatmap(img_psd_heatmap, image_size, pixel_coords)
    #
    #     img_input_slot_cv = np.array(img_psd_heatmap) / 255
    #     # img_psd_cv = cv2.cvtColor(img_psd_np, cv2.COLOR_GRAY2BGR)
    #
    #     # dest_box = pixel_coords[:-1]
    #     # image_size = 400
    #     # # 将 dest_box 中的每个点转换为图像坐标
    #     # transformed_points = np.array(dest_box, dtype=np.int32)
    #     # target_gt = np.ones((image_size, image_size, 3), dtype=np.uint8) * 255  # 白色背景
    #     # cv2.polylines(target_gt, [transformed_points], isClosed=True, color=(0, 0, 0), thickness=2)
    #     # cv2.imwrite("/path/to/ParkingWorld/HOPE_GS/test/test_target_input_box_2.png",
    #     #             np.minimum(target_gt, cv2.cvtColor(img_input_slot_cv, cv2.COLOR_GRAY2BGR)))
    #
    #     return img_input_slot_cv

    def _generate_point_gaussian_heatmap(self, center, image_size=400):
        sigma = self.bev_cfg.point_sigma
        # 创建一个空白图像（全255）
        heatmap = np.zeros((image_size, image_size), dtype=np.float32)

        # 获取图像的高度和宽度
        height, width = heatmap.shape

        # 计算每个像素点到中心点的距离
        for y in range(height):
            for x in range(width):
                # 计算 (x, y) 到 center 的欧氏距离
                distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
                # 计算高斯分布的值
                heatmap[y, x] = np.exp(- (distance ** 2) / (2 * sigma ** 2))
        heatmap = 1 - heatmap
        return heatmap