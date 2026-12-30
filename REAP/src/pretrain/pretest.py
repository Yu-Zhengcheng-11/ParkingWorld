import cv2

import tqdm
from PIL import Image

import torch.utils.data
import torchvision


import sys
sys.path.append('../')


from src.model.perception.perception_actor import PerceptionModel, TargetSelectorModel
# from src.model.utils.model_config_utils import InferenceConfiguration
from src.reap_utils.camera_utils import ProcessImage
from src.pretrain.pretrain_actor import ActorPretrainStrategyModule
from src.reap_utils.camera_utils import CameraInfoParser, get_torch_intrinsics_or_extrinsics, get_normalized_torch_image

from src.config.configs import PretrainConfig
from src.config.config_utils import SimulatorConfig

import os

class PretrainInferenceModule(ActorPretrainStrategyModule):
    def __init__(self, pretrained_cfg: PretrainConfig):
        super().__init__(pretrained_cfg)
        self.pretrained_cfg = pretrained_cfg
        self.perception_model = None
        self.target_selector_model = None

        self.load_model(self.pretrained_cfg.param.pretest_ckpt_path)

    def load_model(self, parking_pth_path):
        print(parking_pth_path)
        use_device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.perception_model = PerceptionModel(agent_cfg=self.pretrained_cfg.agent)
        self.target_selector_model = TargetSelectorModel(bev_cfg=self.pretrained_cfg.agent.bev)

        ckpt = torch.load(parking_pth_path, map_location='cuda:0')
        perception_model_state_dict = {(k.replace('perception_model.', ''), v) for k, v in ckpt['state_dict'].items() if
                                       k.find("perception_model") != -1}
        self.perception_model.load_state_dict(perception_model_state_dict)
        self.perception_model.to(use_device)
        self.perception_model.eval()

        car_park_selector_model_state_dict = {(k.replace('target_selector_model.', ''), v) for k, v in
                                              ckpt['state_dict'].items() if k.find("target_selector_model") != -1}
        self.target_selector_model.load_state_dict(car_park_selector_model_state_dict)
        self.target_selector_model.to(use_device)
        self.perception_model.eval()


    def perception_predict(self, data):
        return self.perception_model(data)


    def car_parking_select_predict(self, predict_psd_map, select_point_map):
        return self.target_selector_model(predict_psd_map, select_point_map)


class PretrainDataModuleInference:
    def __init__(self, pretrained_cfg: PretrainConfig, camera_list):
        self.pretrained_cfg = pretrained_cfg

        self.images_tag = camera_list

        self.intrinsic = {}
        self.extrinsic = {}
        self.images = {}
        for image_tag in self.images_tag:
            self.images[image_tag] = []
        self.occ_2d = []


    def get_data(self, val_scene_path, timestamp):
        occ_path = os.path.join(val_scene_path, "occ", f"{timestamp}.png")
        psd_path = os.path.join(val_scene_path, "psd", f"{timestamp}.png")

        images, intrinsics, extrinsics = self.process_camera(val_scene_path, timestamp)

        occ_2d = torchvision.transforms.ToTensor()(self.process_occ_2d(occ_path))
        occ_2d = occ_2d.long()

        psd_2d = torchvision.transforms.ToTensor()(self.process_psd_2d(psd_path))

        data = {'img_e2e': images, 'intrinsics': intrinsics, 'extrinsics': extrinsics, 'occ_2d': occ_2d, 'psd_2d': psd_2d}

        for item in data:
            data[item] = data[item].unsqueeze(0)
        return data


    def process_camera(self, data_path, timestamp):

        process_width, process_height = (int(self.pretrained_cfg.agent.bev.input_pv_size[0]),
                                         int(self.pretrained_cfg.agent.bev.input_pv_size[1]))
        
        images, intrinsics, extrinsics = [], [], []

        image_info_obj = CameraInfoParser(data_path)
        for image_tag in self.images_tag:
            image_path = os.path.join(data_path, image_tag, f"{timestamp}.png")

            image_obj = ProcessImage(self.load_pil_image(image_path),
                                     image_info_obj.intrinsic[image_tag],
                                     image_info_obj.extrinsic[image_tag],
                                     target_size=(process_width, process_height))
            image_obj.resize_pil_image()
            images.append(get_normalized_torch_image(image_obj.resize_img))
            intrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.resize_intrinsics))
            extrinsics.append(get_torch_intrinsics_or_extrinsics(image_obj.extrinsics))
        images = torch.cat(images, dim=0)
        intrinsics = torch.cat(intrinsics, dim=0)
        extrinsics = torch.cat(extrinsics, dim=0)

        return images, intrinsics, extrinsics


    def process_occ_2d(self, occ_path):
        return self.load_pil_image(occ_path, mode='1')

    def process_psd_2d(self, psd_path):
        return self.load_pil_image(psd_path, mode='L')


    def load_pil_image(self, image_path, mode='RGB'):
        return Image.open(image_path).convert(mode)


class Inference:
    def __init__(self, pre_cfg: PretrainConfig, camera_list):

        self.data_obj = PretrainDataModuleInference(pre_cfg, camera_list)
        self.parking_inference_obj = PretrainInferenceModule(pre_cfg)

    def inference(self, data_path, timestamp):
        data = self.data_obj.get_data(data_path, timestamp)
        pred_bev_feature, pred_depth, pred_occ_feature, predict_psd_feature, predict_occ_map, predict_psd_map = self.parking_inference_obj.perception_predict(data)
        random_coor = self.parking_inference_obj._get_coordinate(data)
        select_point_map = self.parking_inference_obj._generate_gaussian_heatmap(random_coor, data["psd_2d"].shape[2]).cuda()
        _, _, predict_target_map = self.parking_inference_obj.car_parking_select_predict(predict_psd_feature, select_point_map)

        return data, predict_occ_map, predict_psd_map, select_point_map, predict_target_map


if __name__ == "__main__":
    pre_cfg = PretrainConfig()
    camera_list = SimulatorConfig().camera_list

    val_scene_path = os.path.join(pre_cfg.parent_project_dir, "surround2bev_data", "val")
    save_path = os.path.join(pre_cfg.parent_project_dir, "surround2bev_data", "test")

    inference_obj = Inference(pre_cfg, camera_list=camera_list)

    bev_size = pre_cfg.agent.bev.bev_x_bound
    grid_size = int((bev_size[1] - bev_size[0]) / bev_size[2])


    sub_val_scene_list = os.listdir(val_scene_path)

    for item in sub_val_scene_list:
        sub_val_scene_path = os.path.join(val_scene_path, item)

        os.makedirs(os.path.join(save_path, item), exist_ok=True)

        timestamp_list = []
        for filename in os.listdir(os.path.join(sub_val_scene_path, "occ")):
            timestamp_list.append(filename.split(".")[0])

        for timestamp in tqdm.tqdm(timestamp_list):
            data, predict_occ_map, pred_psd_map, select_point_map, predict_target_map = inference_obj.inference(sub_val_scene_path, timestamp)
            gt_bev_image = data["occ_2d"].squeeze() * 255
            predit_bev_image = torch.argmax(predict_occ_map, dim=1).cpu().numpy().squeeze() * 255 # 分类方案
            # predit_bev_image = predict_occ_map.detach().cpu().numpy().squeeze() * 255 # 回归方案

            gt_psd_image = data["psd_2d"].squeeze() * 255
            predit_psd_image = pred_psd_map.detach().cpu().numpy().squeeze() * 255
            select_point_image = select_point_map.detach().cpu().numpy().squeeze() * 255
            predict_target_image = predict_target_map.detach().cpu().numpy().squeeze() * 255

            combined_image = np.hstack((gt_bev_image, np.zeros(shape=(grid_size, 20)),
                                        predit_bev_image, np.zeros(shape=(grid_size, 20)),
                                        gt_psd_image, np.zeros(shape=(grid_size, 20)),
                                        predit_psd_image, np.zeros(shape=(grid_size, 20)),
                                        select_point_image, np.zeros(shape=(grid_size, 20)),
                                        predict_target_image))

            cv2.imwrite(os.path.join(save_path, item, f"{timestamp}.png"), combined_image)
