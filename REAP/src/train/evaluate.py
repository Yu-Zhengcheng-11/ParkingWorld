import sys

sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent

from src.train.scheduler import E2EModelManager, EpisodeManagerSingleThread

from src.interface.data_interface import DataInterface
from src.env.env import Environment



from src.config.configs import TrainConfig


if __name__ == "__main__":
    EVALUATE_EPOCH = 200


    ############## Config
    cfg = TrainConfig()

    cfg.env.collision.collide_stop = True
    cfg.agent.action.use_experience_mean_action = False
    cfg.env.episode_finish.arrive_percentage = 0.75


    ############## Model
    if cfg.agent.policy_type == "sac":
        rl_agent = SACAgent(cfg.agent, use_dropout=False)
    elif cfg.agent.policy_type == "ppo":
        rl_agent = PPOAgent(cfg.agent, use_dropout=False)
    else:
        raise NotImplementedError


    e2e_model_obj = E2EModelManager(train_param_cfg=cfg.param,
                                    rl_agent=rl_agent,
                                    rs_planner=None,
                                    checkpoint_path=cfg.agent.agent_ckpt)

    data_interface_obj = DataInterface(agent_cfg=cfg.agent, val_save_video=cfg.agent.visualization.val_save_video,
                                       val_show_cv_image=cfg.agent.visualization.val_show_cv_image)


    env_obj = Environment(env_cfg=cfg.env, bev_cfg=cfg.agent.bev, data_interface_obj=data_interface_obj)
    episode_obj = EpisodeManagerSingleThread(cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
                                             step_num_init=cfg.agent.step_num_init, use_log=False)

    for episode_num in range(0, EVALUATE_EPOCH):
        episode_obj.reset(episode_num, use_rs_planner=False)
        episode_obj.evaluate()

        print("Episode {}: ".format(episode_num))
        for key, val in episode_obj.metric_obj.get_metric().items():
            if key.find("NGS") != -1 or key.find("AST") != -1:
                print("{}: {:.1f}".format(key, val))
            else:
                print("{}: {:.1f}%".format(key, 100 * val))
        print("====================")
