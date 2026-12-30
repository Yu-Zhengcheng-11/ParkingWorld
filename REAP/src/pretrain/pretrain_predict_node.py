# import rospy
# import cv2
# from PIL import Image as PILImage
# from sensor_msgs.msg import CompressedImage, Image
# from cv_bridge import CvBridge
#
#
# import sys
# sys.path.append('../')

#
# from src.model.perception.perception_actor import ConfigObj
# from src.reap_utils.camera_utils import ProcessImage
# from src.pretrain.pretest import PretrainInferenceModule
# from src.reap_utils.camera_utils import get_torch_intrinsics_or_extrinsics, get_normalized_torch_image
# from src.reap_utils.camera_utils import CameraInfoParser
#
#
#
# class BEVNode:
#     def __init__(self, config_path, camera_info_path):
#         # Load configuration and initialize model
#         self.cfg_obj = ConfigObj()
#
#         self.inference_cfg = self.cfg_obj.get_train_config_obj(config_path)
#         self.inference_module = PretrainInferenceModule(self.inference_cfg)
#
#         # Load intrinsics and extrinsics from JSON file
#         self.image_info_obj = CameraInfoParser(camera_info_path)
#         # with open(camera_info, 'r') as f:
#         #     self.camera_params = json.load(f)[0]
#
#         self.bridge = CvBridge()
#         self.image_topics = ["/driver/fisheye/front/undistorted/compressed", "/driver/fisheye/back/undistorted/compressed",
#                              "/driver/fisheye/left/undistorted/compressed", "/driver/fisheye/right/undistorted/compressed"]
#         # self.image_topics = ["/CAM_FRONT", "/CAM_BACK", "/CAM_LEFT", "/CAM_RIGHT"]
#
#
#         self.image_list = ["CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT"]
#         self.images = {}
#
#         for topic in self.image_topics:
#             print(topic)
#             rospy.Subscriber(topic, CompressedImage, self.image_callback, callback_args=topic)
#             # rospy.Subscriber(topic, Image, self.image_callback, callback_args=topic)
#
#         self.bev_pub = rospy.Publisher("/grid_bev_predict_2", Image, queue_size=1)
#
#     def image_callback(self, msg, topic):
#         # Convert CompressedImage to PIL Image
#
#         np_arr = np.frombuffer(msg.data, np.uint8)
#         cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#
#         height, width = cv_image.shape[:2]
#         new_size = (width // 4, height // 4)
#         cv_image = cv2.resize(cv_image, new_size, interpolation=cv2.INTER_AREA)
#
#         # cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
#         self.images[topic] = PILImage.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
#
#         # If all images are received, process them
#         if len(self.images) == len(self.image_topics):
#             self.process_and_publish()
#
#     def process_and_publish(self):
#         images, intrinsics, extrinsics = [], [], []
#         process_width, process_height = (int(INPUT_PV_SIZE[0]),
#                                          int(INPUT_PV_SIZE[1]))
#
#         for index, topic in enumerate(self.image_topics):
#             cam_name = self.image_list[index]
#
#             image = ProcessImage(self.images[topic], self.image_info_obj.intrinsic[cam_name],
#                                  self.image_info_obj.extrinsic[cam_name], target_size=(process_width, process_height))
#             image.resize_pil_image()
#
#             images.append(get_normalized_torch_image(image.resize_img))
#             intrinsics.append(get_torch_intrinsics_or_extrinsics(image.resize_intrinsics))
#             extrinsics.append(get_torch_intrinsics_or_extrinsics(image.extrinsics))
#
#         # Stack inputs for the model
#         images = torch.cat(images, dim=0)
#         intrinsics = torch.cat(intrinsics, dim=0)
#         extrinsics = torch.cat(extrinsics, dim=0)
#
#         data = {'img_e2e': images.unsqueeze(0),
#                 'intrinsics': intrinsics.unsqueeze(0),
#                 'extrinsics': extrinsics.unsqueeze(0)}
#
#         # Run inference
#         _, _, predict_occ_map, predict_psd_map = self.inference_module.perception_predict(data)
#
#         # Convert to a publishable image
#         bev_image = torch.argmax(predict_occ_map, dim=1).squeeze().cpu().numpy() * 255
#         bev_image = bev_image.astype(np.uint8)
#         bev_msg = self.bridge.cv2_to_imgmsg(bev_image, encoding="mono8")
#
#         # Publish BEV image
#         self.bev_pub.publish(bev_msg)
#
#
# if __name__ == "__main__":
#     rospy.init_node("bev_inference_node")
#
#     config_path = os.path.join(HOPE_GS_PROJECT, "inference_real.yaml")
#     camera_info = os.path.join(SIMULATOR_PROGRAM_PEOJECT, "render")
#     node = BEVNode(config_path, camera_info)
#
#     rospy.spin()
