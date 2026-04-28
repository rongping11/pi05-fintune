from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


RAW_ROOT = Path("./data")    
OUT_ROOT = Path("./lerobot_dataset")
REPO_ID = "press_bottle"
FPS = 30



def read_video_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames


def load_robot_state(path):

    with open(path, "r") as f:
        text = f.read()

    start = text.find("[")
    text = text[start + 1:]  

    end = text.rfind("]")
    text = text[:end]

    data = np.fromstring(text, sep=" ")

    data = data.reshape(-1, 15)

    state = data[:, 1:9].astype(np.float32)

    return state


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        root=OUT_ROOT / REPO_ID,
        fps=FPS,

        features={
            "exterior_image_1_left":{
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "exterior_image_2_left":{
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image_left":{
                "dtype":"image",
                "shape":(480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "joint_position": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["joint_position"],
            },
            "gripper_position":{
                "dtype": "float32",
                "shape": (1,),
                "names": ["joint_position"],
            },
            "actions":{
                "dtype":"float32",
                "shape": (8,),
                "names": ["actions"],
            },
        },
        
        robot_type="panda",
        use_videos=True,
    )

    episode_idx = 0

    for task_dir in sorted(RAW_ROOT.iterdir()):
        if not task_dir.is_dir():   # is_dir = directory or Folder
            continue

        for trial_dir in sorted(task_dir.iterdir()):
            if not trial_dir.is_dir():
                continue

            print("processing:", trial_dir)

            cam1 = trial_dir / "cam1.mp4"
            cam2 = trial_dir / "cam2.mp4"
            state_file = trial_dir / "DATA_follower.m"

            if not cam1.exists():
                continue

            states = load_robot_state(state_file)

            cam1_frames = read_video_frames(cam1)
            cam2_frames = read_video_frames(cam2)

            T = min(len(states), len(cam1_frames), len(cam2_frames))   # align the length of the three Datasets

            if T < 2:
                continue

            states = states[:T]
            cam1_frames = cam1_frames[:T]
            cam2_frames = cam2_frames[:T]

            task_name = "pressing_the_pump"
            # obs_t -> action_{t+1}
            for t in range(T - 1):
                frame = {
                    "exterior_image_1_left":cam1_frames[t],
                    "exterior_image_2_left":cam1_frames[t],
                    "wrist_image_left": cam2_frames[t],
                    "joint_position": states[t][:7],
                    "gripper_position": states[t][7:8],
                    "actions": states[t + 1],
                    "task": task_name,
                }

                dataset.add_frame(frame)

            dataset.save_episode()
            episode_idx += 1

    #dataset.finalize()

    print("done, total episodes:", episode_idx)


if __name__ == "__main__":
    main()