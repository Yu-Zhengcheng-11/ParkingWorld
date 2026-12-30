import torch
PATH = '/path/to/ParkingWorld/HOPE_GS/log/exp/sac_20250507_224117/SAC_2399.pt'
OUTPUT_PATH = '/path/to/ParkingWorld/HOPE_GS/scripts/output.ckpt'

ADD_PLANNING = False


checkpoint = torch.load(PATH, map_location="cuda")
actor_net = checkpoint['actor_net']
# actor_net = checkpoint

di = {"state_dict": {}}
for key in actor_net:
    if key.find("perception_model") != -1 or key.find("target_selector_model") != -1:
        # new_key = key.replace("perception_model", "parking_model")
        di["state_dict"][key] = actor_net[key]

    if ADD_PLANNING and key.find("net") != -1:
        new_key = key.replace("net", "planning_model")
        try:
            di["state_dict"][new_key] = di["state_dict"][key]
        except:
            pass

torch.save(di, OUTPUT_PATH)
