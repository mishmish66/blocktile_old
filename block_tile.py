from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import mani_skill as ms
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import roma
import random
import sapien
import torch
import trimesh
from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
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
    def _create_fully_random(
        cls,
        n_rows: int,
        n_cols: int,
        block_colors: List[str],
        tile_colors: List[str],
        n_empty: int = 0,
        n_tile_only: int = 0,
    ):
        """This function creates a random grid arrangement"""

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
        for color in self.sideboard.block_colors:
            self.source_index_per_color[color][env_idx] = 0
            # Now get the envs where the color is the source
            for source_color in source_colors:
                self.source_index_per_color[source_color][env_idx] = 1

        for color in self.sideboard.tile_colors:
            self.target_index_per_color[color][env_idx] = 0
            # Now get the envs where the color is the target
            for target_color in target_colors:
                self.target_index_per_color[target_color][env_idx] = 1

    def get_source_poses(self, env_idx: Optional[torch.Tensor] = None):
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

    def get_target_poses(self, env_idx: Optional[torch.Tensor] = None):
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
        source_positions = self.indexer.get_source_poses().p
        target_positions = self.indexer.get_target_poses().p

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

    def get_gripper_center(self):
        finger_1_p = self.agent.finger1pad_link.pose.p
        finger_2_p = self.agent.finger2pad_link.pose.p
        gripper_center = (finger_1_p + finger_2_p) / 2

        return gripper_center

    def get_gripper_error_from_source(self):
        gripper_center = self.get_gripper_center()
        source_positions = self.indexer.get_source_poses().p
        return gripper_center - source_positions

    def check_gripper_on_source(self):
        gripper_to_source_error = self.get_gripper_error_from_source()
        cutoff = self.block_half_size * 2 * 0.75

        return torch.linalg.norm(gripper_to_source_error, dim=-1) < cutoff

    def get_source_error_from_target(self):
        source_positions = self.indexer.get_source_poses().p
        target_positions = self.indexer.get_target_poses().p
        return source_positions - target_positions

    def check_source_low_over_target(self):
        source_to_target_error = self.get_source_error_from_target()
        z_diff = source_to_target_error[:, 2]
        xy_error_mag = torch.linalg.norm(source_to_target_error[:, :2], dim=-1)

        xy_cutoff = self.grid_spacing * 0.25
        z_max = self.tile_height * 1.5

        return (xy_error_mag < xy_cutoff) & (z_diff > 0) & (z_diff < z_max)

    def check_source_above_target(self):
        source_to_target_error = self.get_source_error_from_target()
        z_diff = source_to_target_error[:, 2]

        z_max = self.tile_height * 1.5

        return (z_diff > 0) & (z_diff < z_max)

    def compute_stage_0_action(self):
        # if the gripper is not above the workspace, move it up
        gripper_center = self.get_gripper_center()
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

        return action

    def compute_stage_1_action(self):
        # Stage 1 is to rotate the gripper and move it above the source block

        # Get the gripper center
        gripper_center = self.get_gripper_center()
        # Get the source block position
        source_positions = self.indexer.get_source_poses().p

    def get_expert_action(self):
        # Build all the actions an multiplex them later

        # Stage 0 is to move the gripper up above the workspace
        stage_0_action = self.compute_stage_0_action()
