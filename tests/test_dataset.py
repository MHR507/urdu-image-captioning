from PIL import Image

from src.dataset import CocoUrduCaptionDataset, _pick_urdu_caption


def test_pick_urdu_caption_returns_one_translation():
    sample = {"annotations": {"translated_captions": ["ایک", "دو"]}}
    assert _pick_urdu_caption(sample, training=False) == "ایک"


def test_dataset_wraps_sample():
    image = Image.new("RGB", (8, 8))
    dataset = CocoUrduCaptionDataset(
        [{"image": image, "annotations": {"translated_captions": ["ایک تصویر"]}}],
        training=False,
    )
    item = dataset[0]
    assert item["caption"] == "ایک تصویر"
    assert item["image"].mode == "RGB"
