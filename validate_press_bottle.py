import numpy as np
import pandas as pd
import io 


from openpi.training import config as _config
from openpi.policies import policy_config
from PIL import Image 
 

def decode_image(img_dict):
    return np.array(Image.open(io.BytesIO(img_dict["bytes"])))

dataset_path = "/home/rongping/openpi/lerobot_dataset/press_bottle/data/chunk-000/episode_000000.parquet"
checkpoint_path = "/home/rongping/openpi/checkpoints/pi05_press_bottle_lora/test/19999"


config = _config.get_config("pi05_press_bottle_lora")
policy = policy_config.create_trained_policy(config, checkpoint_path)


df = pd.read_parquet(dataset_path)

print("Loaded dataset with length:", len(df))

mae_list = []

# for i in range(20):
#     sample = df.iloc[i]

#     example = {
#         "observation/exterior_image_1_left": decode_image(sample["exterior_image_1_left"]),
#         "observation/exterior_image_2_left": decode_image(sample["exterior_image_2_left"]),
#         "observation/wrist_image_left": decode_image(sample["wrist_image_left"]),
#         "observation/joint_position": sample["joint_position"],
#         "observation/gripper_position": sample["gripper_position"],
#         "prompt": "press bottle",
#     }

#     pred = np.array(policy.infer(example)["actions"])
#     gt = np.array(sample["actions"])

#     pred_first = pred[0, :gt.shape[-1]]

#     error = np.mean(np.abs(pred_first - gt))
#     mae_list.append(error)

#     print("-----")
#     print(f"Frame {i}")
#     print("GT shape   :", gt.shape)
#     print("Pred shape :", pred.shape)
#     print("GT   :", gt[:5])
#     print("Pred :", pred_first[:5])
#     print("MAE  :", error)

# print("==============")
# print("Num frames checked:", len(mae_list))
# print("Average MAE:", np.mean(mae_list))
# print("Min MAE:", np.min(mae_list))
# print("Max MAE:", np.max(mae_list))
horizon = 16

for i in range(20):

    sample = df.iloc[i]

    example = {
        "observation/exterior_image_1_left": decode_image(sample["exterior_image_1_left"]),
        "observation/exterior_image_2_left": decode_image(sample["exterior_image_2_left"]),
        "observation/wrist_image_left": decode_image(sample["wrist_image_left"]),
        "observation/joint_position": sample["joint_position"],
        "observation/gripper_position": sample["gripper_position"],
        "prompt": "press bottle",
    }

    pred = np.array(policy.infer(example)["actions"])   # (16,8)

    # 收集未来16步GT
    gt_seq = []
    for k in range(horizon):
        if i + k >= len(df):
            break
        gt_seq.append(df.iloc[i + k]["actions"])

    gt_seq = np.array(gt_seq)

    # 对齐长度
    pred_seq = pred[:len(gt_seq)]

    # 计算多步MAE
    error = np.mean(np.abs(pred_seq - gt_seq))

    print("-----")
    print(f"Frame {i}")
    print("Pred shape:", pred_seq.shape)
    print("GT shape:", gt_seq.shape)
    print("Multi-step MAE:", error)