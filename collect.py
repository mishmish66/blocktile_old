import click
import gymnasium as gym
import mani_skill as ms
import mediapy as media
import numpy as np
import torch
import zarr
import zarr.storage
from tqdm import tqdm

import block_tile


@click.command()
@click.option(
    "--store_path", default="zdata", help="Local directory for storing Zarr data."
)
@click.option("--num_envs", default=4, help="Number of parallel environments.")
@click.option(
    "--n_trajectories", default=4, help="Number of total trajectories to record."
)
@click.option(
    "--source_colors", default=[], help="Colors for source blocks."
)
def main(store_path, num_envs, n_trajectories, source_colors):
    """
    Collect demonstration trajectories from BlockTile-v0 using a built-in expert policy,
    storing data in a local Zarr store.
    """
    
    if len(source_colors) == 0:
        source_colors = None
    if isinstance(source_colors, str):
        source_colors = [source_colors]

    # Initialize the environment with the user-specified number of parallel envs
    env = gym.make(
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
        source_colors=source_colors,
    )

    # Create a zarr group
    root = zarr.create_group(store=store_path, overwrite=True)

    def add_traj(
        traj_states,
        traj_images,
        traj_actions,
        traj_rewards,
        language_instruction,
        name,
    ):
        """
        Store one trajectory's data in a subgroup within the Zarr file.
        """
        group = root.create_group(name)

        # Create zarr arrays for each type of data
        states_zarray = group.create_array(
            "states", shape=traj_states.shape, dtype=traj_states.dtype
        )
        states_zarray[...] = traj_states

        images_zarray = group.create_array(
            "images", shape=traj_images.shape, dtype=traj_images.dtype
        )
        images_zarray[...] = traj_images

        actions_zarray = group.create_array(
            "actions", shape=traj_actions.shape, dtype=traj_actions.dtype
        )
        actions_zarray[...] = traj_actions

        rewards_zarray = group.create_array(
            "rewards", shape=traj_rewards.shape, dtype=traj_rewards.dtype
        )
        rewards_zarray[...] = traj_rewards

        # Store language instruction as a group attribute
        group.attrs["language_instruction"] = language_instruction

    def collect_trajectories():
        """
        Collect demonstrations until we have n_trajectories total, storing them in the Zarr store.
        """
        obs, info = env.reset()
        n_completed_trajs = 0

        # Prepare a trajectory buffer for each parallel environment
        traj_buffer = [
            {
                "traj_id": i,
                "states": [],
                "images": [],
                "actions": [],
                "rewards": [],
            }
            for i in range(num_envs)
        ]
        next_traj_id = num_envs  # We'll increment from here when we finish a trajectory

        # Some built-in policy state, if the environment requires it
        expert_state = None

        # Track done or truncated (the environment calls them 'terminated' and 'truncated')
        terminated = torch.zeros(num_envs, dtype=torch.bool)
        truncated = torch.zeros(num_envs, dtype=torch.bool)

        pbar = tqdm(total=n_trajectories)

        while n_completed_trajs < n_trajectories:
            # Current step data
            image = obs["sensor_data"]["base_camera"]["rgb"]
            state = obs["extra"]["state"]

            # Get expert action from environment
            expert_action, expert_state = env.unwrapped.get_expert_action(expert_state)
            obs, reward, terminated, truncated, info = env.step(expert_action)

            # Append step data to each env's buffer
            for i in range(num_envs):
                traj_buffer[i]["states"].append(state[i].detach().cpu().numpy())
                traj_buffer[i]["images"].append(image[i].detach().cpu().numpy())
                traj_buffer[i]["actions"].append(
                    expert_action[i].detach().cpu().numpy()
                )
                traj_buffer[i]["rewards"].append(reward[i].detach().cpu().numpy())

            # Identify which envs are done
            reset_mask = terminated | truncated
            done_envs = torch.argwhere(reset_mask).flatten()

            if torch.sum(reset_mask) > 0:
                # For those done envs, handle final data + store the trajectory
                final_state = obs["extra"]["state"].detach().cpu().numpy()
                final_img = (
                    obs["sensor_data"]["base_camera"]["rgb"].detach().cpu().numpy()
                )
                final_reward = reward.detach().cpu().numpy()

                for i in done_envs:
                    i_int = int(i.item())
                    traj_id = traj_buffer[i_int]["traj_id"]

                    # If not truncated and still under total n_trajectories, save the trajectory
                    if (not truncated[i_int]) and (traj_id < n_trajectories):
                        # Add final step data (except we don't add a "final" action,
                        # to match the original collect.py style)
                        state_list = traj_buffer[i_int]["states"] + [final_state[i_int]]
                        img_list = traj_buffer[i_int]["images"] + [final_img[i_int]]
                        action_list = traj_buffer[i_int]["actions"]
                        reward_list = traj_buffer[i_int]["rewards"] + [
                            final_reward[i_int]
                        ]

                        traj_states = np.stack(state_list, axis=0)
                        traj_images = np.stack(img_list, axis=0)
                        traj_actions = np.stack(action_list, axis=0)
                        traj_rewards = np.stack(reward_list, axis=0)

                        # Language instruction, retrieved once per trajectory
                        lang_i = env.unwrapped.get_language_instruction([i_int])[0]

                        # Save to the Zarr store
                        n_digits = len(str(n_trajectories))
                        traj_name = f"traj_{traj_id:0{n_digits}d}"
                        add_traj(
                            traj_states,
                            traj_images,
                            traj_actions,
                            traj_rewards,
                            lang_i,
                            traj_name,
                        )

                        pbar.update(1)
                        n_completed_trajs += 1

                        # If we need more trajectories, assign a new ID for subsequent data
                        new_traj_id = next_traj_id
                        next_traj_id += 1
                    else:
                        # If truncated, or we've reached the total, reuse the same ID
                        new_traj_id = traj_id

                    # Reset the buffer for this env
                    traj_buffer[i_int] = {
                        "traj_id": new_traj_id,
                        "states": [],
                        "images": [],
                        "actions": [],
                        "rewards": [],
                    }

                # Reset those done envs
                obs, info = env.reset(options={"env_idx": done_envs})
                # Reset expert_state for them as well
                expert_state[reset_mask] = 0

        pbar.close()

    # Start data collection
    collect_trajectories()

    # Now that we have all the actions, we can add the 1st and 99th quantile to the root group
    all_actions_list = []
    for traj_name in root.group_keys():
        actions = root[traj_name]["actions"][:]
        all_actions_list.append(actions)

    all_actions = np.concatenate(all_actions_list, axis=0)
    action_1st_quantile = np.quantile(all_actions, 0.01, axis=0)
    action_99th_quantile = np.quantile(all_actions, 0.99, axis=0)
    root.attrs["quantile_01"] = action_1st_quantile.tolist()
    root.attrs["quantile_99"] = action_99th_quantile.tolist()

    print(
        f"Data collection complete: {n_trajectories} trajectories stored in {store_path}."
    )
    print(f"1st quantile of actions: {action_1st_quantile}")
    print(f"99th quantile of actions: {action_99th_quantile}")


if __name__ == "__main__":
    main()
