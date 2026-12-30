import cv2
import numpy as np

from dataclasses import dataclass
# from pydantic.dataclasses import dataclass

from src.config.config_utils import VehicleConfig
from src.reap_utils.vehicle_utils import get_ego_image_utils



@dataclass
class ImageItem:
    tag: str
    color: str
    weight: float
    path: str = None
    image_raw: np.ndarray = None
    image: np.ndarray = None


class ComposeImage:
    def __init__(self, vehicle_cfg: VehicleConfig, di, bev_image_size, bev_resolution):
        self.vehicle_cfg = vehicle_cfg

        self.get_lut_table()

        self.di = di
        self.sum_weight = 0
        for tag, image_item in self.di.items():
            if image_item.image_raw is None:
                if image_item.path is not None:
                    image_item.image_raw = cv2.imread(image_item.path)
                else:
                    if tag == "ego":
                        image_item.image_raw = self.get_ego_image(bev_image_size=bev_image_size, bev_resolution=bev_resolution)
                    else:
                        raise print("Don't have valid image!")

            try:
                if len(image_item.image_raw.shape) == 2:
                    image_item.image_raw = cv2.cvtColor(image_item.image_raw, cv2.COLOR_GRAY2BGR)
                else:
                    image_item.image_raw = image_item.image_raw
            except:
                print()


            image_item.image = self._change_color(image_item.image_raw, image_item.color) if image_item.color != "raw" else image_item.image_raw



            self.sum_weight += image_item.weight

        self.composed_image = self.compose()

    def get_lut_table(self):
        # 创建一个单通道的颜色查找表（LUT）
        LUT_BLUE = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            LUT_BLUE[i, :, :] = [255, i, i]  # BGR 格式
        LUT_GREEN = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            LUT_GREEN[i, :, :] = [i, 255, i]  # BGR 格式
        LUT_RED = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            LUT_RED[i, :, :] = [i, i, 255]  # BGR 格式

        self.LUT_TABLE = {
            "red": LUT_RED,
            "green": LUT_GREEN,
            "blue": LUT_BLUE,
        }


    def get_shape(self):
        image_shape = None
        for index, (tag, image_item) in enumerate(self.di.items()):
            if index == 0:
                image_shape = image_item.image_raw.shape
                continue
            if image_item.image_raw.shape != image_shape:
                raise print("Don't have same shape")
        return image_shape


    def compose(self):
        merged_img = np.zeros(self.get_shape(), dtype=np.float32)
        for tag, image_item in self.di.items():
            merged_img += image_item.image * image_item.weight / self.sum_weight
        composed_image = np.clip(merged_img, 0, 255).astype(np.uint8)
        return composed_image

    def get_ego_image(self, bev_image_size, bev_resolution):
        return get_ego_image_utils(vehicle_cfg=self.vehicle_cfg, bev_image_size=bev_image_size, bev_resolution=bev_resolution)

    def _change_color(self, image, color_tag="red"):
        image_copy = image.copy()
        if len(image.shape) == 2:
            image_copy = cv2.cvtColor(image_copy, cv2.COLOR_GRAY2BGR)
        return cv2.LUT(image_copy, self.LUT_TABLE[color_tag])


if __name__ == "__main__":
    composed_color = {
        "occ": ImageItem(tag="occ", color="raw", weight=0.3,
                         path="/path/to/ParkingWorld/surround2bev_data/backup/train/dk_2025-02-22_14-53-05_41_0_2/bev/00001.png"),
        "psd": ImageItem(tag="psd", color="green", weight=0.3,
                         path="/path/to/ParkingWorld/surround2bev_data/backup/train/dk_2025-02-22_14-53-05_41_0_2/psd/00001.png"),
        "target": ImageItem(tag="target", color="red", weight=0.5,
                            path="/path/to/ParkingWorld/autoencoder_data/target/val/000042.png"),
        "ego": ImageItem(tag="ego", color="raw", weight=0.3)
    }
    compose_obj = ComposeImage(composed_color)

    cv2.imshow("test", compose_obj.composed_image)
    cv2.waitKey(0)
