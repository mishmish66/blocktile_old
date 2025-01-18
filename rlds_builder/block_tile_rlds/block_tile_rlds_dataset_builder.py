"""block_tile_rlds dataset with simple split generation."""

import dataclasses
from typing import List, Optional

import numpy as np
import tensorflow_datasets as tfds
import zarr


@dataclasses.dataclass
class BlockTileRLDSConfig(tfds.core.BuilderConfig):
    block_colors: Optional[List[str]] = None
    tile_colors: Optional[List[str]] = None


class Builder(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for block_tile dataset."""

    MANUAL_DOWNLOAD_INSTRUCTIONS = "Get it"
    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Initial release.",
    }
    BUILDER_CONFIGS = [
        BlockTileRLDSConfig(name="all", description="All block and tile colors"),
        BlockTileRLDSConfig(
            name="purple_block_all_tiles",
            description="Only purple blocks all tiles",
            block_colors=["purple"],
        ),
        BlockTileRLDSConfig(
            name="purple_orange_blocks_all_tiles",
            description="Only purple and orange blocks all tiles",
            block_colors=["purple", "orange"],
        ),
        BlockTileRLDSConfig(
            name="purple_orange_cyan_blocks_all_tiles",
            description="Only purple, orange, and cyan blocks all tiles",
            block_colors=["purple", "orange", "cyan"],
        ),
    ]

    def _info(self) -> tfds.core.DatasetInfo:
        """Returns the dataset metadata."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    # Example features. Adjust or expand as needed.
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(shape=(224, 224, 3)),
                                    "state": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,), dtype=np.float32
                            ),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "language_instruction": tfds.features.Text(),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            # "action_normalization": tfds.features.FeaturesDict(
                            #     {
                            #         "quantile_01": tfds.features.Tensor(
                            #             shape=(7,), dtype=np.float32
                            #         ),
                            #         "quantile_99": tfds.features.Tensor(
                            #             shape=(7,), dtype=np.float32
                            #         ),
                            #     }
                            # )
                        }
                    ),
                }
            ),
            supervised_keys=None,  # or ("image", "label") if you want to supervise
            homepage="https://dataset-homepage/",
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Returns SplitGenerators with a simple train/val split."""

        zarr_root = zarr.open_group(store=str(dl_manager.manual_dir), mode="r")
        all_keys = list(zarr_root.keys())

        return {
            "train": self._generate_examples(all_keys, dl_manager.manual_dir),
        }

    def get_default_builder_config(self):
        return super().get_default_builder_config()

    def _generate_examples(self, keylist, zarr_root_path):
        """Yields examples (key, example) from the dataset."""

        # The logic here is unchanged from your original example.
        def _process_episode(key):
            zarr_root = zarr.open_group(store=str(zarr_root_path), mode="r")
            quantile_01 = np.array(zarr_root.attrs["quantile_01"])
            quantile_99 = np.array(zarr_root.attrs["quantile_99"])
            zgroup = zarr_root[key]
            images = zgroup["images"]
            states = zgroup["states"]
            actions = zgroup["actions"]
            rewards = np.array(zgroup["rewards"], dtype=np.float32)
            language_instruction = zgroup.attrs["language_instruction"]

            timesteps = rewards.shape[0]
            episode = []

            def normalize_action(action):
                """Scale and shift such that quantile_01 is -1 and quantile_99 is 1."""
                scale = (quantile_99 - quantile_01) / 2
                center = (quantile_99 + quantile_01) / 2
                return ((action - center) / scale).astype(np.float32)

            for t in range(timesteps):
                episode.append(
                    {
                        "observation": {
                            "image": images[t],
                            "state": states[t],
                        },
                        "action": (
                            # normalize_action(actions[t])
                            actions[t]
                            if t < timesteps - 1
                            else np.zeros_like(actions[0])
                            # Dummy action for the last step
                        ),
                        "discount": 0.9975,
                        "reward": rewards[t],
                        "is_first": t == 0,
                        "is_last": t == (timesteps - 1),
                        "is_terminal": t == (timesteps - 1),
                        "language_instruction": language_instruction,
                    }
                )

            return key, {
                "steps": episode,
                "episode_metadata": {
                    # "action_normalization": {
                    #     "quantile_01": quantile_01,
                    #     "quantile_99": quantile_99,
                    # },
                },
            }

        # beam = tfds.core.lazy_imports.apache_beam
        # return beam.Create(keylist) | beam.Map(_process_episode)

        for key in keylist:
            yield _process_episode(key)
