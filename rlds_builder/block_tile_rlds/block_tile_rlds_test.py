"""block_tile dataset."""

from . import block_tile_rlds_dataset_builder
import tensorflow_datasets as tfds


class block_tile_rlds_test(tfds.testing.DatasetBuilderTestCase):
    """Tests for block_tile dataset."""

    # TODO(block_tile):
    DATASET_CLASS = block_tile_rlds_dataset_builder.block_tile_rlds
    SPLITS = {
        "train": 3,  # Number of fake train example
        "test": 1,  # Number of fake test example
    }

    # If you are calling `download/download_and_extract` with a dict, like:
    #   dl_manager.download({'some_key': 'http://a.org/out.txt', ...})
    # then the tests needs to provide the fake output paths relative to the
    # fake data directory
    # DL_EXTRACT_RESULT = {'some_key': 'output_file1.txt', ...}


if __name__ == "__main__":
    tfds.testing.test_main()
