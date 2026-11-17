from verl.utils.dataset.rl_dataset import RLHFDataset


class CapRLImageDataset(RLHFDataset):
    """Read the published CapRL-QA-75K Parquet shards directly."""

    def _build_messages(self, example: dict) -> list[dict]:

        image = example.pop("image")
        image_input = image if isinstance(image, dict) else {"image": image}

        # Use the resize bounds from the original image training code.
        example[self.image_key] = [{**image_input, "min_pixels": 4 * 28 * 28, "max_pixels": 1_000_000}]

        if not example["reward_model"]["ground_truth"]:
            raise ValueError(f"Image {example['id']} has no QA ground truth")

        return super()._build_messages(example)
