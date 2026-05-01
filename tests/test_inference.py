from PIL import Image

from src.inference import UrduCaptionGenerator


def test_generator_generate_decodes_caption():
    class Processor:
        def __call__(self, images, return_tensors):
            import torch

            return {"pixel_values": torch.zeros(1, 3, 224, 224)}

    class Model:
        def generate(self, **kwargs):
            import torch

            return torch.tensor([[1, 2, 3]])

    class Tokenizer:
        lang_code_to_id = {"ur_PK": 250004}

        def decode(self, ids, skip_special_tokens=True):
            return "ایک تصویر"

    generator = UrduCaptionGenerator(Model(), Tokenizer(), Processor(), "cpu")
    assert generator.generate(Image.new("RGB", (4, 4))) == "ایک تصویر"
