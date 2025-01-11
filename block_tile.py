import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import mani_skill as ms
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import sapien
import torch
import trimesh
from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import rotation_conversions as ms_rot
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose

from distinct_colors import color_dict, color_map


def get_colors(n):
    # Get the smallest list of colors with more than n colors
    color_counts = color_dict.keys()

    for color_count in color_counts:
        if color_count >= n:
            return color_dict[color_count]

    raise ValueError("Could not find a color list with enough colors")


@dataclass
class GridArrangement:
    """A class to store an arrangement of blocks and tiles in a grid"""

    block_colors: np.ndarray[str]
    tile_colors: np.ndarray[str]

    source_color: Optional[str] = None
    target_color: Optional[str] = None

    @classmethod
    def _create_random_with_target(
        cls,
        n_rows: int,
        n_cols: int,
        block_colors: List[str],
        tile_colors: List[str],
        source_color: str,
        target_color: str,
        n_empty: int = 0,
        n_tile_only: int = 0,
    ):

        # Remove the source color from the block colors and the target color from the tile colors
        block_colors = block_colors.copy()
        block_colors.remove(source_color)
        tile_colors = tile_colors.copy()
        tile_colors.remove(target_color)

        # Start with all indices
        all_inds = np.arange(n_rows * n_cols)
        # Shuffle and turn into a list
        np.random.shuffle(all_inds)
        tile_inds_remaining = np.copy(all_inds).tolist()
        np.random.shuffle(all_inds)
        block_inds_remaining = np.copy(all_inds).tolist()
        # Pop the source and target indices

        # slice off indices for empty cells
        empty_inds = tile_inds_remaining[:n_empty]
        tile_inds_remaining = tile_inds_remaining[n_empty:]
        # Remove the empty indices from the block indices as well
        block_inds_remaining = list(set(block_inds_remaining) - set(empty_inds))
        # Shuffle the block indices again because by casting to a set we lost the order
        random.shuffle(block_inds_remaining)

        # Now slice off block indices for tile-only cells
        tile_only_inds = block_inds_remaining[:n_tile_only]
        block_inds_remaining = block_inds_remaining[n_tile_only:]

        # Now select source and target indices
        source_ind = block_inds_remaining.pop()
        target_ind = block_inds_remaining.pop()
        tile_inds_remaining.remove(target_ind)

        # Select random colors for the remaining tiles and blocks
        flat_grid_tile_colors = np.random.choice(
            tile_colors, size=len(tile_inds_remaining), replace=False
        )
        flat_grid_block_colors = np.random.choice(
            block_colors, size=len(block_inds_remaining), replace=False
        )

        # Now assign the colors to the grid
        grid_tile_colors = np.full((n_rows, n_cols), None, dtype=object)
        grid_block_colors = np.full((n_rows, n_cols), None, dtype=object)

        grid_tile_colors.ravel()[tile_inds_remaining] = flat_grid_tile_colors
        grid_block_colors.ravel()[block_inds_remaining] = flat_grid_block_colors

        # Set the source and target
        grid_block_colors.ravel()[source_ind] = source_color
        grid_tile_colors.ravel()[target_ind] = target_color

        return cls(grid_block_colors, grid_tile_colors)

    @classmethod
    def create_random(
        cls,
        n_rows: int,
        n_cols: int,
        block_colors: List[str],
        tile_colors: List[str],
        source_colors: Optional[List[str]] = None,
        target_colors: Optional[List[str]] = None,
        n_empty: int = 0,
        n_tile_only: int = 0,
    ) -> Tuple["GridArrangement", str, str]:
        """Generates a random grid arrangement with a source and target color

        Returns:
            (GridArrangement, str, str): A tuple containing the grid arrangement, source color, and target color
        """
        # If source and target colors are not specified, use all block and tile colors
        if source_colors is None:
            source_colors = block_colors
        if target_colors is None:
            target_colors = tile_colors

        # Choose a random source and target color
        source_color = np.random.choice(source_colors)
        target_color = np.random.choice(target_colors)

        return (
            cls._create_random_with_target(
                n_rows,
                n_cols,
                block_colors,
                tile_colors,
                source_color,
                target_color,
                n_empty,
                n_tile_only,
            ),
            source_color,
            target_color,
        )


class BlockTileSideboard:
    def __init__(
        self,
        scene,
        block_half_size: float,
        tile_half_size: float,
        tile_height: float,
        block_colors: Iterable[str],
        tile_colors: Iterable[str],
    ):
        self.scene = scene
        self.block_half_size = block_half_size
        self.tile_half_size = tile_half_size
        self.tile_height = tile_height

        self.block_colors = list(block_colors)
        self.tile_colors = list(tile_colors)

        self.spacing = 0.01
        self.offset = 100

        # Build one cube for each cube color

        self.blocks: Dict[str, ms.Actor] = {}  # stores sapien actors by color
        self.block_sideboard_xyzqs: Dict[str, np.ndarray] = {}

        next_block_pos = np.array(
            [self.offset, 0, 0], dtype=np.float64
        )  # start with the offset pos
        for block_color_key in self.block_colors:
            # Store the position
            self.block_sideboard_xyzqs[block_color_key] = np.copy(
                next_block_pos
            ), np.array([1, 0, 0, 0], dtype=np.float64)
            # Build the tile in sideboard position and store the reference
            block_pose = ms.Pose.create_from_pq(
                *self.block_sideboard_xyzqs[block_color_key]
            )
            color_code = color_map[block_color_key]
            color_arr = [*mcolors.hex2color(color_code), 1]
            block = actors.build_cube(
                self.scene,
                half_size=self.block_half_size,
                color=color_arr,
                initial_pose=block_pose,
                name=f"{block_color_key}_block",
            )
            self.blocks[block_color_key] = block
            # Increment the next block position
            center_spacing = self.block_half_size * 2 + self.spacing
            next_block_pos += np.array([center_spacing, 0, 0])

        # Build one tile for each tile color

        self.tiles: Dict[str, ms.Actor] = {}
        self.tile_sideboard_xyzqs: Dict[str, np.ndarray] = {}

        block_tile_center_spacing = (
            self.block_half_size + self.tile_half_size + self.spacing
        )
        next_tile_pos = np.array(
            [self.offset, block_tile_center_spacing, 0], dtype=np.float64
        )  # start with the offset pos
        for tile_color_key in self.tile_colors:
            # Store the position
            self.tile_sideboard_xyzqs[tile_color_key] = np.copy(
                next_tile_pos
            ), np.array([1, 0, 0, 0], dtype=np.float64)
            # Build the tile in sideboard position and store the reference
            tile_half_sizes = [
                # size of the tile
                self.tile_half_size,  # x
                self.tile_half_size,  # y
                self.tile_height / 2,  # z
            ]
            tile_pose = ms.Pose.create_from_pq(
                *self.tile_sideboard_xyzqs[tile_color_key]
            )
            color_code = color_map[tile_color_key]
            color_arr = [*mcolors.hex2color(color_code), 1]
            tile = actors.build_box(
                self.scene,
                half_sizes=tile_half_sizes,
                color=color_arr,
                initial_pose=tile_pose,
                name=f"{tile_color_key}_tile",
            )
            self.tiles[tile_color_key] = tile
            # Increment the next tile position
            center_spacing = self.tile_half_size * 2 + self.spacing
            next_tile_pos += np.array([center_spacing, 0, 0])

    def restore_sideboard(self, env_idx: torch.Tensor):
        """This function restores the blocks and tiles in envs specified by env_idx to the sideboard"""
        # Reset blocks
        for block_color_key in self.block_colors:
            block = self.blocks[block_color_key]
            color_pose = ms.Pose.create_from_pq(
                *self.block_sideboard_xyzqs[block_color_key]
            )
            block[env_idx].set_pose(color_pose[env_idx])

        # Reset tiles
        for tile_color_key in self.tile_colors:
            tile = self.tiles[tile_color_key]
            color_pose = ms.Pose.create_from_pq(
                *self.tile_sideboard_xyzqs[tile_color_key]
            )
            tile[env_idx].set_pose(color_pose[env_idx])

    def create_pose_tensors(
        self, env_idx: torch.Tensor, dtype=torch.float32
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """This function creates tensors of positions for blocks and tiles in the sideboard"""
        # Creates a dictionary of tensors for blocks and tiles tiled by the number of envs

        block_xyzqs = {}

        for block_color_key in self.block_colors:
            sideboard_xyz, sideboard_q = self.block_sideboard_xyzqs[block_color_key]
            block_xyzqs[block_color_key] = (
                torch.tensor(sideboard_xyz).to(dtype).tile(len(env_idx), 1),
                torch.tensor(sideboard_q).to(dtype).tile(len(env_idx), 1),
            )

        tile_xyzqs = {}
        for tile_color_key in self.tile_colors:
            sideboard_xyz, sideboard_q = self.tile_sideboard_xyzqs[tile_color_key]
            tile_xyzqs[tile_color_key] = (
                torch.tensor(sideboard_xyz).to(dtype).tile(len(env_idx), 1),
                torch.tensor(sideboard_q).to(dtype).tile(len(env_idx), 1),
            )

        return block_xyzqs, tile_xyzqs

    @property
    def num_envs(self):
        return self.scene.num_envs


class SideboardIndexer:
    def __init__(
        self,
        sideboard: BlockTileSideboard,
    ):
        self.sideboard = sideboard
        self.target_index_per_color = {
            color: torch.zeros(self.sideboard.num_envs, dtype=torch.bool)
            for color in sideboard.block_colors
        }
        self.source_index_per_color = {
            color: torch.zeros(self.sideboard.num_envs, dtype=torch.bool)
            for color in sideboard.tile_colors
        }

    def update_index(
        self,
        env_idx: torch.Tensor,
        source_colors: List[str],
        target_colors: List[str],
    ):
        # Clear the source and target indices
        for color in self.sideboard.block_colors:
            self.source_index_per_color[color][env_idx] = 0
        for color in self.sideboard.tile_colors:
            self.target_index_per_color[color][env_idx] = 0

        # Now set the source and target indices
        for this_env_idx, source_color in zip(env_idx, source_colors):
            self.source_index_per_color[source_color][this_env_idx] = 1
        for this_env_idx, target_color in zip(env_idx, target_colors):
            self.target_index_per_color[target_color][this_env_idx] = 1

    def get_source_pose(self, env_idx: Optional[torch.Tensor] = None):
        # Make an empty pose tensor
        raw_example_pose = self.sideboard.blocks[
            self.sideboard.block_colors[0]
        ].pose.raw_pose
        new_raw = torch.empty_like(raw_example_pose)
        source_poses = ms.Pose(raw_pose=new_raw)
        # Now fill in the positions for each color
        for color in self.sideboard.block_colors:
            color_indexer = self.source_index_per_color[color]
            color_poses = self.sideboard.blocks[color].pose[color_indexer]
            source_poses.raw_pose[color_indexer] = color_poses.raw_pose
        # Return the source positions
        if env_idx is None:
            return source_poses
        else:
            return source_poses[env_idx]

    def get_target_pose(self, env_idx: Optional[torch.Tensor] = None):
        # Make an empty pose tensor
        raw_example_pose = self.sideboard.tiles[
            self.sideboard.tile_colors[0]
        ].pose.raw_pose
        new_raw = torch.empty_like(raw_example_pose)
        target_poses = ms.Pose(raw_pose=new_raw)
        # Now fill in the positions for each color
        for color in self.sideboard.tile_colors:
            color_indexer = self.target_index_per_color[color]
            color_poses = self.sideboard.tiles[color].pose[color_indexer]
            target_poses.raw_pose[color_indexer] = color_poses.raw_pose
        # Return the target positions
        if env_idx is None:
            return target_poses
        else:
            return target_poses[env_idx]


def compute_rotation_error(pose_1: ms.Pose, pose_2: ms.Pose):
    inverse_pose_1 = pose_1.inv()
    relative_pose = inverse_pose_1 * pose_2
    axis_angle = ms_rot.quaternion_to_axis_angle(relative_pose.q)
    return torch.norm(axis_angle, dim=-1)


def compute_position_error(pose_1: ms.Pose, pose_2: ms.Pose):
    return torch.norm(pose_1.p - pose_2.p, dim=-1)


@register_env("BlockTile-v0", max_episode_steps=250)
class BlockTileEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda"]

    agent: Panda

    # goal_radius = 0.1
    block_half_size = 0.02
    tile_height = 0.01
    tile_half_size = 0.03

    grid_spacing = 0.075

    def __init__(
        self,
        *args,
        source_colors: Optional[Iterable[str]] = None,
        target_colors: Optional[Iterable[str]] = None,
        block_colors: Iterable[str] = None,
        tile_colors: Iterable[str] = None,
        rows: int = 3,
        cols: int = 3,
        n_empty: int = 1,
        n_tile_only: int = 2,
        robot_uids="panda",
        robot_init_qpos_noise=0.02,
        **kwargs,
    ):

        colors_needed = rows * cols - n_empty
        color_set = get_colors(colors_needed)

        if block_colors is None:
            block_colors = color_set
        if tile_colors is None:
            tile_colors = color_set

        if source_colors is None:
            source_colors = block_colors
        if target_colors is None:
            target_colors = tile_colors

        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.n_rows = rows
        self.n_cols = cols
        self.n_empty = n_empty
        self.n_tile_only = n_tile_only

        self.source_colors = list(source_colors)
        self.target_colors = list(target_colors)

        self.block_colors = list(block_colors)
        self.tile_colors = list(tile_colors)

        self.source_color = {}
        self.target_color = {}

        self.blocks = []
        self.tiles = []

        super().__init__(
            *args,
            robot_uids=robot_uids,
            **kwargs,
        )

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0, 0, 1]))

    def _load_scene(self, options: dict):

        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        self.tile_cube_pairs = []

        # Build the cube sideboard
        self.block_tile_sideboard = BlockTileSideboard(
            self.scene,
            block_half_size=self.block_half_size,
            tile_half_size=self.tile_half_size,
            tile_height=self.tile_height,
            block_colors={color: color_map[color] for color in self.block_colors},
            tile_colors={color: color_map[color] for color in self.tile_colors},
        )

        self.indexer = SideboardIndexer(self.block_tile_sideboard)

    def get_all_nominal_grid_xy(self):
        """This function returns xys for the grid"""
        grid_width = self.grid_spacing * (self.n_cols - 1)
        row_positions = torch.linspace(
            0, self.grid_spacing * (self.n_rows - 1), self.n_rows
        )
        col_positions = torch.linspace(-grid_width / 2, grid_width / 2, self.n_cols)
        xs, ys = torch.meshgrid(row_positions, col_positions, indexing="ij")

        return xs, ys

    def get_all_nominal_tile_xyz(self):
        """This function returns xyzs for the tiles in the grid"""
        xs, ys = self.get_all_nominal_grid_xy()
        zs = torch.ones_like(xs) * self.tile_height / 2

        # Create a tensor of size [n_rows, n_cols, 3] with the x, y, z positions of the tiles
        tile_xyzs = torch.stack([xs, ys, zs], dim=-1)

        return tile_xyzs

    def get_all_nominal_block_xyz(self):
        """This function returns xyzs for the blocks in the grid"""
        xs, ys = self.get_all_nominal_grid_xy()
        zs = torch.ones_like(xs) * (self.tile_height + self.block_half_size)

        # Create a tensor of size [n_rows, n_cols, 3] with the x, y, z positions of the blocks
        block_xyzs = torch.stack([xs, ys, zs], dim=-1)

        return block_xyzs

    def get_all_noisy_block_xyzqs(self, env_idx: torch.Tensor):
        nom_xyzs = self.get_all_nominal_block_xyz()
        nom_qs = torch.tensor([1, 0, 0, 0]).tile(self.n_rows, self.n_cols, 1)

        batch_size = len(env_idx)
        xyz_noise = (
            torch.randn(batch_size, *nom_xyzs.shape)
            * self.grid_spacing
            / 25
            * torch.tensor([1, 1, 0])
        )
        # Clamp the noise to be within a third of a grid spacing
        xyz_noise_clamped = torch.clamp(
            xyz_noise, -self.grid_spacing / 25, self.grid_spacing / 25
        )
        noised_xyzs = nom_xyzs[None] + xyz_noise_clamped

        pm_angle = np.pi / 12  # 30 degrees
        z_rot_noise = torch.randn(batch_size, self.n_rows, self.n_cols) * pm_angle
        # Clamp the noise to be within +- 30 degrees
        half_z_rot_noise_clamped = torch.clamp(z_rot_noise, -pm_angle, pm_angle) / 2
        half_z_rot_noise_cos = torch.cos(half_z_rot_noise_clamped)
        half_z_rot_noise_sin = torch.sin(half_z_rot_noise_clamped)
        q_noise = torch.stack(
            [
                half_z_rot_noise_cos,
                torch.zeros_like(z_rot_noise),
                torch.zeros_like(z_rot_noise),
                half_z_rot_noise_sin,
            ],
            dim=-1,
        )

        # Add noise to the positions
        noised_qs = q_noise  # Implement something smarter later :3

        return noised_xyzs, noised_qs

    def get_all_noisy_tile_xyzqs(self, env_idx: torch.Tensor):
        nom_xyzs = self.get_all_nominal_tile_xyz()
        nom_qs = torch.tensor([1, 0, 0, 0]).tile(self.n_rows, self.n_cols, 1)

        batch_size = len(env_idx)
        xyz_noise = (
            torch.randn(batch_size, *nom_xyzs.shape)
            * self.grid_spacing
            / 20
            * torch.tensor([1, 1, 0])
        )
        # Clamp the noise to be within a half of a grid spacing
        xyz_noise_clamped = torch.clamp(
            xyz_noise, -self.grid_spacing / 20, self.grid_spacing / 20
        )
        noised_xyzs = nom_xyzs[None] + xyz_noise_clamped

        pm_angle = np.pi / 12  # 30 degrees
        z_rot_noise = torch.randn(batch_size, self.n_rows, self.n_cols) * pm_angle / 2
        # Clamp the noise to be within +- 30 degrees
        half_z_rot_noise_clamped = torch.clamp(z_rot_noise, -pm_angle, pm_angle) / 2
        half_z_rot_noise_cos = torch.cos(half_z_rot_noise_clamped)
        half_z_rot_noise_sin = torch.sin(half_z_rot_noise_clamped)
        q_noise = torch.stack(
            [
                half_z_rot_noise_cos,
                torch.zeros_like(z_rot_noise),
                torch.zeros_like(z_rot_noise),
                half_z_rot_noise_sin,
            ],
            dim=-1,
        )

        # Add noise to the positions
        noised_qs = q_noise  # Implement something smarter later :3

        return noised_xyzs, noised_qs

    def arrange_board(
        self, env_idx: torch.Tensor, grid_arrangement: List[GridArrangement]
    ):
        """This function arranges blocks and tiles according to the grid arrangements"""
        if len(env_idx) != len(grid_arrangement):
            raise ValueError("env_idx and grid_arrangement must have the same length")

        # Let's begin by creating grid positions for each block and tile
        block_xyzs, block_qs = self.get_all_noisy_block_xyzqs(env_idx)
        tile_xyzs, tile_qs = self.get_all_noisy_tile_xyzqs(env_idx)

        # Now we need to assign the positions to the correct tiles and blocks
        block_xyzqs_dict, tile_xyzqs_dict = (
            self.block_tile_sideboard.create_pose_tensors(env_idx)
        )

        # Now we populate the block and tile pos tensors with the relevant grid positions
        for env_index, grid_arr in enumerate(grid_arrangement):
            # Unpack the grid arrangement
            env_block_xyzs = block_xyzs[env_index]
            env_tile_xyzs = tile_xyzs[env_index]
            env_block_qs = block_qs[env_index]
            env_tile_qs = tile_qs[env_index]

            for row_index, col_index in np.ndindex(self.n_rows, self.n_cols):
                # Get the colors from the grid arrangement
                block_color = grid_arr.block_colors[row_index][col_index]
                tile_color = grid_arr.tile_colors[row_index][col_index]
                # Assign the copy the positions for the grid location into the relevant item positions
                # This places the correctly colored blocks and tiles in the correct grid positions
                if tile_color is not None:
                    relevant_tile_xyzs, relevant_tile_qs = tile_xyzqs_dict[tile_color]
                    relevant_tile_xyzs[env_index] = env_tile_xyzs[row_index, col_index]
                    relevant_tile_qs[env_index] = env_tile_qs[row_index, col_index]
                if block_color is not None:
                    relevant_block_xyzs, relevant_block_qs = block_xyzqs_dict[
                        block_color
                    ]
                    relevant_block_xyzs[env_index] = env_block_xyzs[
                        row_index, col_index
                    ]
                    relevant_block_qs[env_index] = env_block_qs[row_index, col_index]

        # Now we assign the positions colorwise
        for block_color in block_xyzqs_dict.keys():
            block = self.block_tile_sideboard.blocks[block_color]
            block_p, block_q = block_xyzqs_dict[block_color]
            block_pose = Pose.create_from_pq(p=block_p, q=block_q)
            block.set_pose(block_pose)

        for tile_color in tile_xyzqs_dict.keys():
            tile = self.block_tile_sideboard.tiles[tile_color]
            tile_p, tile_q = tile_xyzqs_dict[tile_color]
            tile_pose = Pose.create_from_pq(p=tile_p, q=tile_q)
            tile.set_pose(tile_pose)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # useing torch.device context manager to auto create tensors
        # on CPU/CUDA depending on self.device, the device the env runs on
        with torch.device(self.device):
            # use the TableSceneBuilder to init all objects in that scene builder
            self.table_scene.initialize(env_idx)

            # Randomize the colors and layout of the tiles and cubes
            b = len(env_idx)
            # Create random grids for each env
            grid_batch, source_color_per_grid, target_color_per_grid = [], [], []
            for _ in range(b):
                grid, source_color, target_color = GridArrangement.create_random(
                    self.n_rows,
                    self.n_cols,
                    self.block_colors,
                    self.tile_colors,
                    self.source_colors,
                    self.target_colors,
                    n_empty=self.n_empty,
                    n_tile_only=self.n_tile_only,
                )
                grid_batch.append(grid)
                source_color_per_grid.append(source_color)
                target_color_per_grid.append(target_color)

            # Make a list version of the env_idx
            env_idx_list = env_idx.tolist()

            self.source_color.update(
                {
                    i: source_color
                    for i, source_color, in zip(env_idx_list, source_color_per_grid)
                }
            )
            self.target_color.update(
                {
                    i: target_color
                    for i, target_color, in zip(env_idx_list, target_color_per_grid)
                }
            )

            self.indexer.update_index(
                env_idx, source_color_per_grid, target_color_per_grid
            )
            # Arrange the board
            self.arrange_board(env_idx, grid_batch)

    @property
    def _default_sensor_configs(self):
        # registers one 128x128 camera looking at the robot, cube, and target
        # a smaller sized camera will be lower quality, but render faster
        base_cam_pose = sapien_utils.look_at(eye=[0.3, 0, 0.5], target=[0, 0, 0])
        base_cam = CameraConfig(
            "base_camera",
            pose=base_cam_pose,
            width=128,
            height=128,
            fov=np.pi / 2,
            near=0.01,
            far=100,
        )

        side_cam_pose = sapien_utils.look_at(eye=[0.0, 0.3, 0.4], target=[0, 0, 0.2])
        side_cam = CameraConfig(
            "side_camera",
            pose=side_cam_pose,
            width=128,
            height=128,
            fov=np.pi / 2,
            near=0.01,
            far=100,
        )

        return [base_cam, side_cam]

    @property
    def _default_human_render_camera_configs(self):
        # registers a more high-definition (512x512) camera used just for rendering when render_mode="rgb_array" or calling env.render_rgb_array()
        pose = sapien_utils.look_at([0.6, 0.0, 0.6], [0.0, 0.0, 0.2])
        return CameraConfig(
            "render_camera", pose=pose, width=512, height=512, fov=1, near=0.01, far=100
        )

    def evaluate(self):
        # success is achieved when the target cube's xy position on the table is above the center of the target tile
        source_positions = self.indexer.get_source_pose().p
        target_positions = self.indexer.get_target_pose().p

        # Make a tensor of where the source position is above the target position within an xy margin of 0.25 * grid_spacing
        xy_dist = torch.linalg.norm(
            source_positions[:, :2] - target_positions[:, :2], dim=-1
        )
        z_dist = source_positions[:, 2] - target_positions[:, 2]
        success = (xy_dist < 0.25 * self.grid_spacing) & (z_dist > 0)

        return {
            "success": success,
        }

    def get_source_obss(self):
        trimesh_boxes = []

        # For each env make a trimesh box around the source block
        for i in range(self.block_tile_sideboard.num_envs):
            block_color = self.source_color[i]
            block = self.block_tile_sideboard.blocks[block_color]
            block_pose = block.pose[i]
            extents = np.array([block.half_size * 2] * 3)

            # Extract transformation matrix
            source_block_transform = block_pose.to_transformation_matrix()

            box = trimesh.creation.box(
                extents=extents,
                transform=source_block_transform.numpy(),
            )
            trimesh_boxes.append(box)

        return trimesh_boxes

    def get_target_obss(self):
        trimesh_boxes = []

        # For each env make a trimesh box around the target tile
        for i in range(self.block_tile_sideboard.num_envs):
            tile_color = self.target_color[i]
            tile = self.block_tile_sideboard.tiles[tile_color]
            tile_pose = tile.pose[i]
            extents = np.array(
                [tile.half_sizes[0] * 2, tile.half_sizes[1] * 2, tile.half_sizes[2] * 2]
            )

            # Extract transformation matrix
            target_tile_transform = tile_pose.to_transformation_matrix()

            box = trimesh.creation.box(
                extents=extents,
                transform=target_tile_transform.numpy(),
            )
            trimesh_boxes.append(box)

        return trimesh_boxes

    def get_grasp_pose(self) -> ms.Pose:
        gripper_pose = self.agent.tcp.pose
        gripper_frame_grasp_pose = ms.Pose.create_from_pq(
            p=torch.zeros_like(gripper_pose.p),
            q=torch.zeros_like(gripper_pose.q),
        )
        grasp_axis_angle = torch.zeros_like(gripper_pose.p)
        grasp_axis_angle[..., 0] = np.pi
        gripper_frame_grasp_pose.q[:] = ms_rot.axis_angle_to_quaternion(
            grasp_axis_angle
        )[None]

        world_frame_grasp_pose = gripper_pose * gripper_frame_grasp_pose

        return world_frame_grasp_pose

    def get_gripper_error_from_source(self):
        gripper_center = self.get_grasp_pose().p
        source_positions = self.indexer.get_source_pose().p
        return gripper_center - source_positions

    def check_gripper_on_source(self):
        gripper_to_source_error = self.get_gripper_error_from_source()

        xy_cutoff = self.block_half_size * 1.25
        z_upper = self.block_half_size * 0.25
        z_lower = self.block_half_size * 0.5

        xy_inside = (
            torch.linalg.norm(gripper_to_source_error[..., :2], dim=-1) < xy_cutoff
        )
        z_error = gripper_to_source_error[..., 2]
        z_inside = (z_error > z_upper) & (z_error < z_lower)

        return xy_inside & z_inside

    def check_grasp_rotated_with_source(self):
        grasp_pose = self.get_grasp_pose()
        source_pose = self.indexer.get_source_pose()

        rotation_error = compute_rotation_error(grasp_pose, source_pose)
        rotation_thold = np.pi / 6

        return rotation_error < rotation_thold

    def check_gripper_above_workspace(self):
        grasp_position = self.get_grasp_pose().p
        return grasp_position[..., 2] > 0.1

    def check_ready_to_descend_to_source(self):
        grasp_pose = self.get_grasp_pose()
        source_pose = self.indexer.get_source_pose()

        xy_dist = torch.norm(grasp_pose.p[..., :2] - source_pose.p[..., :2], dim=-1)
        z_err = grasp_pose.p[..., 2] - source_pose.p[..., 2]

        inverse_gripper_rot = grasp_pose.inv().q
        source_rot = source_pose.q
        rot_diff = ms_rot.quaternion_multiply(inverse_gripper_rot, source_rot)
        axis_angle_rot_err = ms_rot.quaternion_to_axis_angle(rot_diff)
        angle_err = torch.norm(axis_angle_rot_err, dim=-1)

        xy_cutoff = self.block_half_size * 2 * 0.75
        z_cutoff = self.block_half_size * 2 * 0.75
        angle_cutoff = np.pi / 6

        within_xy = xy_dist < xy_cutoff
        within_z = z_err > -z_cutoff
        within_angle = angle_err < angle_cutoff

        return within_xy & within_z & within_angle

    def check_grasped(self):
        # Check if it is grasping any block
        is_grasping_any = torch.stack(
            [
                self.agent.is_grasping(block)
                for block in self.block_tile_sideboard.blocks.values()
            ],
            dim=-1,
        ).any(dim=-1)

        return is_grasping_any

    def check_grasp_over_target(self, xy_margin=1.0):
        grasp_pose = self.get_grasp_pose()
        target_pose = self.indexer.get_target_pose()

        xy_dist = torch.norm(grasp_pose.p[..., :2] - target_pose.p[..., :2], dim=-1)
        xy_cutoff = self.block_half_size * xy_margin
        z_dist = grasp_pose.p[..., 2] - target_pose.p[..., 2]
        z_lower = 0.0

        xy_inside = xy_dist < xy_cutoff
        z_inside = z_dist > z_lower

        return xy_inside & z_inside

    def check_source_over_target(self, xy_margin=0.4):
        source_positions = self.indexer.get_source_pose().p
        target_positions = self.indexer.get_target_pose().p

        # Make a tensor of where the source position is above the target position within an xy margin of 0.25 * grid_spacing
        xy_dist = torch.linalg.norm(
            source_positions[:, :2] - target_positions[:, :2], dim=-1
        )
        z_dist = source_positions[:, 2] - target_positions[:, 2]
        xy_cutoff = xy_margin * 2 * self.block_half_size
        z_lower = 0

        xy_inside = xy_dist < xy_cutoff
        z_inside = z_dist > z_lower
        return xy_inside & z_inside

    def check_gripper_moving_slowly(self, max_speed=0.01):
        gripper_vel = self.agent.tcp.linear_velocity
        gripper_speed = torch.norm(gripper_vel, dim=-1)
        return gripper_speed < max_speed

    def check_gripper_slow_xy(self, max_speed=0.01):
        gripper_vel = self.agent.tcp.linear_velocity
        gripper_speed = torch.norm(gripper_vel[..., :2], dim=-1)
        return gripper_speed < max_speed

    def pose_to_pose_action(
        self,
        world_frame_current_pose: ms.Pose,
        world_frame_goal_pose: ms.Pose,
        max_translation=0.1,
        max_rotation=0.1,
    ):
        # Get the pose of the goal in gripper frame
        current_frame_goal_pose = world_frame_current_pose.inv() * world_frame_goal_pose
        # Now rotate that into world frame
        pure_rotation_world_to_current = ms.Pose.create_from_pq(
            p=torch.zeros_like(world_frame_current_pose.p),
            q=world_frame_current_pose.q,
        )
        rotate_current_to_world = pure_rotation_world_to_current.inv()
        world_frame_current_to_goal = rotate_current_to_world * current_frame_goal_pose

        # Now we need to compute the action which is in axis-angle format
        axis_angle = ms_rot.quaternion_to_axis_angle(world_frame_current_to_goal.q)
        position_delta = world_frame_current_to_goal.p

        # Clamp the position delta to be within 0.025, and the axis angle to be within 0.1

        position_delta_mag = torch.norm(position_delta, dim=-1, keepdim=True)
        axis_angle_mag = torch.norm(axis_angle, dim=-1, keepdim=True)

        position_delta_unit = position_delta / (position_delta_mag + 1e-3)
        axis_angle_unit = axis_angle / (axis_angle_mag + 1e-3)

        position_delta_clamped_mag = torch.clamp(
            position_delta_mag, max=max_translation
        )
        axis_angle_clamped_mag = torch.clamp(axis_angle_mag, max=max_rotation)

        position_delta_clamped = position_delta_unit * position_delta_clamped_mag
        axis_angle_clamped = axis_angle_unit * axis_angle_clamped_mag

        action = torch.empty(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=position_delta.dtype,
            device=position_delta.device,
        )
        action[:, :3] = position_delta_clamped
        action[:, 3:6] = -axis_angle_clamped  # Rotations are negated for some reason
        action[:, 6] = 0

        return action

    def grasp_to_pose_action(
        self, world_frame_goal_pose: ms.Pose, max_translation=0.1, max_rotation=0.1
    ):
        # Get the gripper pose
        world_frame_grasp_pose = self.get_grasp_pose()

        action = self.pose_to_pose_action(
            world_frame_grasp_pose,
            world_frame_goal_pose,
            max_translation,
            max_rotation,
        )

        return action

    def compute_stage_0_action(self):
        # if the gripper is not above the workspace, move it up
        gripper_center = self.get_grasp_pose().p
        target_z = 0.5
        # Clamp so that it doesn't go down (stage 0 is to move up)
        z_error = torch.clamp(target_z - gripper_center[..., 2], min=0)
        needs_to_go_up = gripper_center[..., 2] < target_z
        action = torch.zeros(
            gripper_center.shape[0],
            7,
            dtype=gripper_center.dtype,
            device=gripper_center.device,
        )

        action[:, 2] = z_error
        action[:, 6] = 1

        return action

    def compute_stage_1_action(self):
        # Get the source block pose
        world_frame_goal_pose = self.indexer.get_source_pose()
        # Add z height to the source block so that the gripper hovers above it
        world_frame_goal_pose.p[..., 2] += 0.25

        action = self.grasp_to_pose_action(world_frame_goal_pose)
        action[:, 6] = 0.5

        return action

    def compute_stage_2_action(self):
        """Stage 2 is to move the gripper onto the source block"""
        # Get the target tile pose
        world_frame_goal_pose = self.indexer.get_source_pose()

        action = self.grasp_to_pose_action(world_frame_goal_pose)
        action[:, 6] = 0.5

        return action

    def compute_stage_3_action(self):
        """Stage 3 is to close the gripper onto the source block"""
        action = torch.zeros(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=torch.float32,
            device=self.device,
        )
        action[:, 6] = -1

        return action

    def compute_stage_4_action(self):
        """Stage 4 is to lift up the gripper along the z axis while clenching the gripper"""
        # Build an empty action
        action = torch.zeros(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=torch.float32,
            device=self.device,
        )

        # Set the z axis to move up
        action[:, 2] = 0.1
        # Set the gripper to close
        action[:, 6] = -1

        return action

    def compute_stage_5_action(self):
        """Stage 5 is to move the gripper to a pregrasp position above the target tile"""
        # Get the target tile pose
        world_frame_goal_pose = self.indexer.get_target_pose()
        world_frame_source_pose = self.indexer.get_source_pose()
        # Add z height to the source block so that the gripper hovers above it
        world_frame_goal_pose.p[..., 2] += 0.15

        action = self.pose_to_pose_action(
            world_frame_source_pose, world_frame_goal_pose, max_translation=0.1
        )
        action[:, 6] = -1

        return action

    def compute_stage_6_action(self):
        """Stage 6 is to move the gripper down to the target tile slowly"""
        # Get the target tile pose
        world_frame_goal_pose = self.indexer.get_target_pose()
        # Add to the z height so that the block is above the target tile
        world_frame_goal_pose.p[..., 2] += (
            self.block_half_size + self.tile_height / 2 + 0.01
        )
        # Add to the y (idk why)
        world_frame_goal_pose.p[..., 1] += 0.01
        world_frame_source_pose = self.indexer.get_source_pose()

        action = self.pose_to_pose_action(
            world_frame_source_pose, world_frame_goal_pose, max_translation=0.1
        )
        action[:, 6] = -1

        return action

    def compute_stage_7_action(self):
        """Stage 7 is to open the gripper onto the target tile"""
        action = torch.zeros(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=torch.float32,
            device=self.device,
        )
        action[:, 6] = 1

        return action

    def compute_stage_8_action(self):
        """Stage 8 is to move the gripper up along the z axis while opening the gripper"""
        # Build an empty action
        action = torch.zeros(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=torch.float32,
            device=self.device,
        )

        # Set the z axis to move up
        action[:, 2] = 0.1
        # Set the gripper to open
        action[:, 6] = 1

        return action

    def compute_null_action(self):
        result = torch.zeros(
            self.block_tile_sideboard.num_envs,
            7,
            dtype=torch.float32,
            device=self.device,
        )

        return result

    def get_expert_action(self, state=None):
        # Build all the actions an multiplex them later

        action_list = [
            self.compute_stage_0_action(),  # Stage 0 is to move up
            self.compute_stage_1_action(),  # Stage 1 is to rotate and move above the source block
            self.compute_stage_2_action(),  # Stage 2 is to move onto the source block
            self.compute_stage_3_action(),  # Stage 3 is to close the gripper
            self.compute_stage_4_action(),  # Stage 4 is to lift up the gripper with the block
            self.compute_stage_5_action(),  # Stage 5 is to move to a preplace position
            self.compute_stage_6_action(),  # Stage 6 is to move down to the target tile
            self.compute_stage_7_action(),  # Stage 7 is to release the block
            self.compute_stage_8_action(),  # Stage 8 is to lift the gripper
            self.compute_null_action(),  # Null action
        ]
        action_stack = torch.stack(action_list, dim=0)

        if state is None:
            state = torch.zeros(
                self.block_tile_sideboard.num_envs,
                dtype=torch.int,
                device=self.device,
            )
        else:
            state = state.clone()

        # Now we need to decide which action to take
        # First check if the gripper is above the workspace
        gripper_above_workspace = self.check_gripper_above_workspace()
        gripper_in_pregrasp = self.check_ready_to_descend_to_source()
        gripper_on_source = self.check_gripper_on_source()
        grasp_over_target = self.check_grasp_over_target()
        is_grasping = self.check_grasped()

        source_over_target = self.check_source_over_target(xy_margin=0.2)
        source_low = self.indexer.get_source_pose().p[..., 2] < (
            self.tile_height + self.block_half_size + 0.01
        )
        source_high = self.indexer.get_source_pose().p[..., 2] > 0.1
        grasp_slow = self.check_gripper_moving_slowly()

        stages = torch.zeros(
            self.block_tile_sideboard.num_envs,
            len(action_list),
            dtype=torch.int32,
            device=self.device,
        )

        has_grasped = state >= 4
        has_arrived_at_target = state >= 7
        has_placed = state >= 8

        # Go through state backwards to advance every stage that is done
        advance_to_9 = (has_placed * gripper_above_workspace) & (state == 8)
        state[advance_to_9] = 9  # Null action
        advance_to_8 = ~gripper_above_workspace & (state == 7)
        state[advance_to_8] = 8  # Retract gripper
        advance_to_7 = source_low & source_over_target & (state == 6)
        state[advance_to_7] = 7  # Release
        advance_to_6 = grasp_over_target & (state == 5)
        state[advance_to_6] = 6  # Descend to target
        advance_to_5 = source_high & (state == 4)
        state[advance_to_5] = 5  # Move to preplace
        advance_to_4 = is_grasping & (state == 3)
        state[advance_to_4] = 4  # Lift source
        advance_to_3 = gripper_on_source & (state == 2)
        state[advance_to_3] = 3  # Grasp source
        advance_to_2 = gripper_in_pregrasp & (state == 1)
        state[advance_to_2] = 2  # Descend to source
        advance_to_1 = gripper_above_workspace & (state == 0)
        state[advance_to_1] = 1  # Go to pregrasp
        # Stage 0 (move up) is the first so it doesn't need to be advanced to

        # # Stage 0 (move up) is valid always
        # stages[:, 0] = 1
        # # Stage 1 (go to pre grasp) is valid when the gripper is above the workspace
        # stages[:, 1] = gripper_above_workspace * 2
        # # Stage 2 (descend to source) is valid when the gripper is above the source
        # stages[:, 2] = gripper_in_pregrasp * 3
        # # Stage 3 (grasp source) is valid when the gripper is on the source
        # stages[:, 3] = gripper_on_source * 4
        # # Stage 4 (lift source) is valid when the gripper is on the source and closed
        # stages[:, 4] = has_grasped * 5
        # # Stage 5 (move to preplace) is valid when the source is above the workspace and the gripper is closed
        # stages[:, 5] = source_high * has_grasped * 6
        # # Stage 6 (descend to target) is valid when the gripper is above the target
        # stages[:, 6] = (grasp_over_target | has_arrived_at_target) * has_grasped * 7
        # # Stage 7 (release) is valid when the source is low over the target and the gripper is closed
        # stages[:, 7] = (
        #     (has_arrived_at_target * source_low * source_over_target) | has_placed
        # ) * 8
        # # Stage 8 (lift gripper) is valid when the source is low over the target and the gripper is open
        # stages[:, 8] = has_placed * 9
        # # Stage 9 (null action) is valid when the source is low over the target and the gripper is above the workspace
        # stages[:, 9] = has_placed * gripper_above_workspace * 10

        # Now we need to multiplex the actions, find the highest stage that is valid for each env
        # To do this we flip the last axis of the stages tensor and find the first 1
        actions = action_stack[state, torch.arange(len(state))]

        return actions, state
