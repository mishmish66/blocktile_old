import random
import zipfile

import gymnasium as gym
import mani_skill as ms
import mediapy as media
import numpy as np
import torch
import zarr
import zarr.storage
from tqdm import tqdm

import block_tile

if __name__ == "__main__":

    num_envs = 4 # 512
    env = gym.make(
        # "PushCube-v1",
        "BlockTile-v0",
        render_mode="sensors",  # "rgb_array",
        obs_mode="rgb",
        num_envs=num_envs,
        control_mode="pd_ee_delta_pose",
        rows=3,
        cols=3,
        n_empty=2,
        n_tile_only=2,
        reward_mode="sparse",
    )

    store = zarr.storage.ZipStore(
        path="zdata.zarr.zip", mode="w", compression=zipfile.ZIP_LZMA
    )
    root = zarr.create_group(store=store)

    def add_traj(
        traj_qpos,
        traj_qvel,
        traj_images,
        trajectory_actions,
        traj_rewards,
        language_instruction,
        name,
    ):
        group = root.create_group(name)
        # print(f"Adding trajectory {name}")

        qpos_zarray = group.create_array(
            "qpos", shape=traj_qpos.shape, dtype=traj_qpos.dtype
        )
        qpos_zarray[...] = traj_qpos

        qvel_zarray = group.create_array(
            "qvel", shape=traj_qvel.shape, dtype=traj_qvel.dtype
        )
        qvel_zarray[...] = traj_qvel

        images_zarray = group.create_array(
            "images", shape=traj_images.shape, dtype=traj_images.dtype
        )
        images_zarray[...] = traj_images

        actions_zarray = group.create_array(
            "actions", shape=trajectory_actions.shape, dtype=trajectory_actions.dtype
        )
        actions_zarray[...] = trajectory_actions

        rewards_zarray = group.create_array(
            "rewards", shape=traj_rewards.shape, dtype=traj_rewards.dtype
        )
        rewards_zarray[...] = traj_rewards

        group.attrs["language_instruction"] = language_instruction

    # Run the environment and render until we have the requisite number of trajectories
    def collect_trajectories(n_trajectories):
        obs, info = env.reset()
        n_completed_trajs = 0
        next_traj_id = 0
        traj_buffer = []
        for i in range(num_envs):
            traj_buffer.append(
                {
                    "qpos": [],
                    "qvel": [],
                    "image": [],
                    "action": [],
                    "reward": [],
                    "traj_id": next_traj_id,
                }
            )
            next_traj_id += 1

        expert_state = None

        pbar = tqdm(total=n_trajectories)

        while n_completed_trajs < n_trajectories:
            # frame = env.render()
            image = obs["sensor_data"]["base_camera"]["rgb"]
            qpos = obs["agent"]["qpos"]
            qvel = obs["agent"]["qvel"]

            expert_action, expert_state = env.unwrapped.get_expert_action(expert_state)
            obs, reward, terminated, truncated, info = env.step(expert_action)

            # append the frame and action to the buffer
            for i in range(num_envs):
                traj_buffer[i]["qpos"].append(qpos[i].detach().cpu().numpy())
                traj_buffer[i]["qvel"].append(qvel[i].detach().cpu().numpy())
                traj_buffer[i]["image"].append(image[i].detach().cpu().numpy())
                traj_buffer[i]["action"].append(expert_action[i].detach().cpu().numpy())
                traj_buffer[i]["reward"].append(reward[i].detach().cpu().numpy())

            # Shove the terminated trajectories into the zarr
            reset_mask = truncated | terminated
            env_idx = torch.argwhere(reset_mask).flatten()

            # Reset all the done trajectories
            if torch.sum(reset_mask) > 0:
                final_qpos = obs["agent"]["qpos"].detach().cpu().numpy()
                final_qvel = obs["agent"]["qvel"].detach().cpu().numpy()
                final_img = (
                    obs["sensor_data"]["base_camera"]["rgb"].detach().cpu().numpy()
                )
                final_reward = reward.detach().cpu().numpy()
                for i in env_idx:
                    traj_id = traj_buffer[i]["traj_id"]
                    #  Make sure the demo collection was successful and we still need trajectories
                    if not truncated[i] and traj_id < n_trajectories:
                        qpos_list = traj_buffer[i]["qpos"] + [final_qpos[i]]
                        qvel_list = traj_buffer[i]["qvel"] + [final_qvel[i]]
                        img_list = traj_buffer[i]["image"] + [final_img[i]]
                        action_list = traj_buffer[i]["action"]  # No final action
                        reward_list = traj_buffer[i]["reward"] + [final_reward[i]]

                        traj_qpos = np.stack(qpos_list)
                        traj_qvel = np.stack(qvel_list)
                        traj_images = np.stack(img_list)
                        traj_actions = np.stack(action_list)
                        traj_rewards = np.stack(reward_list)

                        lang_i = env.unwrapped.get_language_instruction([i])[0]

                        n_digits = len(str(n_trajectories))
                        add_traj(
                            traj_qpos,
                            traj_qvel,
                            traj_images,
                            traj_actions,
                            traj_rewards,
                            lang_i,
                            f"traj_{traj_id:0{n_digits}d}",
                        )
                        pbar.update(1)
                        n_completed_trajs += 1

                        new_traj_id = next_traj_id
                        next_traj_id += 1

                    else:
                        new_traj_id = traj_id  # If it was truncated, we need to keep the same traj_id

                    traj_buffer[i] = {  # reset the buffer
                        "qpos": [],
                        "qvel": [],
                        "image": [],
                        "action": [],
                        "reward": [],
                        "traj_id": new_traj_id,
                    }

                # Reset  the envs and the expert state
                obs, info = env.reset(options={"env_idx": env_idx})
                expert_state[reset_mask] = 0

    collect_trajectories(4) # 4096)
    pass
