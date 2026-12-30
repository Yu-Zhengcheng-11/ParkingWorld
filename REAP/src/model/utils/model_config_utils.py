
import datetime
# from pydantic.dataclasses import dataclass

import os
import os.path

from src.config.configs import PretrainConfig




    # def get_inference_config_obj(self, inference_config):
    #     with open(inference_config, 'r') as yaml_file:
    #         try:
    #             config_yaml = yaml.safe_load(yaml_file)
    #             inference_config_obj = PretrainConfig(**config_yaml)
    #         except yaml.YAMLError:
    #             logger.exception("Open {} failed!", inference_config)
    #     inference_config_obj.train_meta_config = self.get_train_config_obj()
    #     return inference_config_obj
