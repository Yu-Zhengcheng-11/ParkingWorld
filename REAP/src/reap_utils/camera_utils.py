import copy
import os

import numpy as np
from PIL import Image
import torch
import torchvision

from pyquaternion import Quaternion
import json

import random

def get_normalized_torch_image(image: Image):
    torch_convert = torchvision.transforms.Compose(
        [torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return torch_convert(np.array(image)).unsqueeze(0)

def get_torch_intrinsics_or_extrinsics(intrinsic: np.array):
    return torch.from_numpy(intrinsic).float().unsqueeze(0)



class CameraInfoParser:
    def __init__(self, parser_dir, camera_file_name):
        self.parser_dir = parser_dir
        self.camera_file_name = camera_file_name

        self.camera_info = self.json_content()
        self.update_info()

    def json_content(self):
        def get_json_content(json_file_path: str):
            try:
                with open(json_file_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                raise ValueError(f"Error reading JSON file '{json_file_path}': {e}!")

        file = os.path.join(self.parser_dir, self.camera_file_name)
        if not os.path.exists(file):
            file = os.path.join(self.parser_dir, "camera_para.json")
        ret = get_json_content(file)
        if type(ret) is list:
            ret = ret[0]
        return ret

    def update_info(self):

        intrinsic, extrinsic = {}, {}

        for camera_name in self.camera_info:
            special_sensor_content = self.camera_info[camera_name]
            C_v_raw2v = np.array(
                [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])  # nuscenes车体坐标系是前，左，上，为了和图像对齐，先转换为前，右，下
            C_c2v_raw = np.eye(4)
            C_c2v_raw[:3, :3] = Quaternion(special_sensor_content["rotation"]).rotation_matrix
            C_c2v_raw[:3, -1] = np.array(special_sensor_content["translation"]).tolist()
            C_c2v = C_v_raw2v @ C_c2v_raw

            intrinsic[camera_name] = np.array(special_sensor_content["camera_intrinsic"])
            extrinsic[camera_name] = C_c2v

        self.intrinsic, self.extrinsic = intrinsic, extrinsic



    def save_to_json(self, output_file):
        with open(output_file, 'w') as f:
            json.dump(self.camera_info, f, indent=4)



class CamParaDisturb:
    def __init__(self, camera_info_dir, ext_disturb_xy, ext_disturb_z, ext_disturb_angle, intrinsics_scale):
        self.camera_info_dir = camera_info_dir
        self.ext_disturb_xy = ext_disturb_xy
        self.ext_disturb_z = ext_disturb_z
        self.ext_disturb_angle = ext_disturb_angle
        self.intrinsics_scale = intrinsics_scale

    def random_quaternion_perturbation(self, q, angle_degrees=3):
        if not isinstance(q, Quaternion):
            q = Quaternion(w=q[0], x=q[1], y=q[2], z=q[3])

        angle_radians = np.deg2rad(angle_degrees)

        random_angle = random.uniform(-angle_radians, angle_radians)

        # 生成随机单位向量作为旋转轴
        axis = np.random.randn(3)
        axis /= np.linalg.norm(axis)  # 归一化为单位向量

        perturbation_quat = Quaternion(axis=axis, angle=random_angle)

        # 组合原始四元数与扰动四元数
        perturbed_q = perturbation_quat * q

        return list(perturbed_q)

    def get_camera_info_obj(self):
        camera_info_obj_adj = CameraInfoParser(self.camera_info_dir, "camera_para_four.json")
        camera_info_obj_adj.camera_info["CAM_LEFT"]["translation"][0] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_FRONT"]["translation"][0] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["translation"][0] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_BACK"]["translation"][0] += np.random.uniform(*self.ext_disturb_xy)

        camera_info_obj_adj.camera_info["CAM_LEFT"]["translation"][1] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_FRONT"]["translation"][1] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["translation"][1] += np.random.uniform(*self.ext_disturb_xy)
        camera_info_obj_adj.camera_info["CAM_BACK"]["translation"][1] += np.random.uniform(*self.ext_disturb_xy)

        camera_info_obj_adj.camera_info["CAM_LEFT"]["translation"][2] += np.random.uniform(*self.ext_disturb_z)
        camera_info_obj_adj.camera_info["CAM_FRONT"]["translation"][2] += np.random.uniform(*self.ext_disturb_z)
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["translation"][2] += np.random.uniform(*self.ext_disturb_z)
        camera_info_obj_adj.camera_info["CAM_BACK"]["translation"][2] += np.random.uniform(*self.ext_disturb_z)

        camera_info_obj_adj.camera_info["CAM_LEFT"]["rotation"] = self.random_quaternion_perturbation(
            camera_info_obj_adj.camera_info["CAM_LEFT"]["rotation"], angle_degrees=self.ext_disturb_angle)
        camera_info_obj_adj.camera_info["CAM_FRONT"]["rotation"] = self.random_quaternion_perturbation(
            camera_info_obj_adj.camera_info["CAM_FRONT"]["rotation"], angle_degrees=self.ext_disturb_angle)
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["rotation"] = self.random_quaternion_perturbation(
            camera_info_obj_adj.camera_info["CAM_RIGHT"]["rotation"], angle_degrees=self.ext_disturb_angle)
        camera_info_obj_adj.camera_info["CAM_BACK"]["rotation"] = self.random_quaternion_perturbation(
            camera_info_obj_adj.camera_info["CAM_BACK"]["rotation"], angle_degrees=self.ext_disturb_angle)

        intrinsics_scale = np.random.uniform(*self.intrinsics_scale)
        camera_info_obj_adj.camera_info["CAM_BACK"]["camera_intrinsic"][0][0] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_BACK"]["camera_intrinsic"][1][1] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_FRONT"]["camera_intrinsic"][0][0] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_FRONT"]["camera_intrinsic"][1][1] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_LEFT"]["camera_intrinsic"][0][0] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_LEFT"]["camera_intrinsic"][1][1] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["camera_intrinsic"][0][0] *= intrinsics_scale
        camera_info_obj_adj.camera_info["CAM_RIGHT"]["camera_intrinsic"][1][1] *= intrinsics_scale

        camera_info_obj_adj.update_info()

        return camera_info_obj_adj



import cv2
from PIL import Image, ImageEnhance
import numpy as np
import random

class ProcessImage:
    def __init__(self, pil_image: Image, intrinsics, extrinsics, target_size=(256, 256), use_domain_adaptation=False):
        self.pil_image = pil_image

        if use_domain_adaptation:
            self.pil_image = self.domain_adaptation_with_noise(self.pil_image)

        # image_np_raw = copy.deepcopy(np.array(self.pil_image))
        # image_np_processed = copy.deepcopy(np.array(self.pil_image))

        # cv2.imshow("image2", cv2.cvtColor(image_np_processed, cv2.COLOR_RGB2BGR))
        # cv2.waitKey(0)
        # cv2.imshow("image", cv2.cvtColor(image_np_raw, cv2.COLOR_RGB2BGR))
        # cv2.waitKey(0)



        self.intrinsics = intrinsics
        self.extrinsics = extrinsics

        self.image_width, self.image_height = self.pil_image.size
        self.target_width, self.target_height = target_size
        self.width_scale = self.target_width / self.image_width
        self.height_scale = self.target_height / self.image_height

        self.resize_img = None
        self.resize_intrinsics = None


    def domain_adaptation_with_noise(self, image_pil, noise_factor=0.05, temperature_factor=0.1):
        def generate_normalized_weights():
            weights = np.random.rand(3)  # Generate 3 random values
            weights /= np.sum(weights)  # Normalize to make the sum equal to 1
            return weights

        def apply_grayscale_with_custom_weights(image_pil):
            image_np = np.array(image_pil)  # Convert to NumPy array

            # Generate custom weights for each channel (e.g., for R, G, B channels)
            r_weights = generate_normalized_weights()  # Random weights for R channel
            g_weights = generate_normalized_weights()  # Random weights for G channel
            b_weights = generate_normalized_weights()  # Random weights for B channel

            # Apply weighted grayscale formula to each channel
            r_channel = np.dot(image_np, r_weights)  # Apply R weights
            g_channel = np.dot(image_np, g_weights)  # Apply G weights
            b_channel = np.dot(image_np, b_weights)  # Apply B weights

            # Stack the results into three channels (RGB)
            image_np = np.stack([r_channel, g_channel, b_channel], axis=-1)

            return Image.fromarray(np.uint8(image_np))

        if random.random() < 0.5:
            enhancer = ImageEnhance.Brightness(image_pil)
            image_pil = enhancer.enhance(random.uniform(0.5, 2.0))  # Brightness adjustment

        if random.random() < 0.6:
            enhancer = ImageEnhance.Contrast(image_pil)
            image_pil = enhancer.enhance(random.uniform(0.5, 2.0))  # Contrast adjustment

        if random.random() < 0.5:
            enhancer = ImageEnhance.Color(image_pil)
            image_pil = enhancer.enhance(random.uniform(0.5, 2.0))  # Color adjustment

        if random.random() < 0.2:
            image_pil = apply_grayscale_with_custom_weights(image_pil)

        if random.random() < 0.5:
            image_np = np.array(image_pil)
            # Add temperature adjustment by tweaking the R/G/B channels separately
            temp_factor = random.uniform(1 - temperature_factor, 1 + temperature_factor)
            image_np = np.clip(image_np * temp_factor, 0, 255).astype(np.uint8)
            image_pil = Image.fromarray(image_np)

        if random.random() < 0.5:
            image_np = np.array(image_pil)
            row, col, ch = image_np.shape
            noise = np.random.normal(0, noise_factor * 255, (row, col, ch))  # Gaussian noise
            image_np = np.clip(image_np + noise, 0, 255).astype(np.uint8)
            image_pil = Image.fromarray(image_np)

        if random.random() < 0.5:
            image_np = np.array(image_pil)
            image_np = image_np[..., ::-1]
            image_pil = Image.fromarray(image_np)

        return image_pil

    def resize_pil_image(self):
        self.resize_img = self.pil_image.resize((self.target_width, self.target_height), resample=Image.NEAREST)
        self.resize_intrinsics = self._update_intrinsics()
        return self.resize_img, self.resize_intrinsics

    def _update_intrinsics(self):
        updated_intrinsics = self.intrinsics.copy()
        # Adjust intrinsics scale due to resizing
        updated_intrinsics[0, 0] *= self.width_scale
        updated_intrinsics[0, 2] *= self.width_scale
        updated_intrinsics[1, 1] *= self.height_scale
        updated_intrinsics[1, 2] *= self.height_scale

        return updated_intrinsics


def process_images(camera_info_obj, gs_pil_images, camera_list, process_width=256, process_height=256, use_domain_adaptation=False):
    images, intrinsics, extrinsics = [], [], []
    for image_tag in camera_list:
        image_obj = ProcessImage(gs_pil_images[image_tag],
                                 camera_info_obj.intrinsic[image_tag],
                                 camera_info_obj.extrinsic[image_tag],
                                 target_size=(process_width, process_height),
                                 use_domain_adaptation=use_domain_adaptation)
        image_obj.resize_pil_image()
        images.append(get_normalized_torch_image(image_obj.resize_img))
        intrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.resize_intrinsics))
        extrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.extrinsics))
    images = torch.cat(images, dim=0)
    intrinsics = torch.cat(intrinsics, dim=0)
    extrinsics = torch.cat(extrinsics, dim=0)

    return {"images": images, "intrinsics": intrinsics, "extrinsics": extrinsics}