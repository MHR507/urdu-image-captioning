from PIL import Image

from src.inference import generate_caption


def caption_image(image: Image.Image, checkpoint_path: str = "models/best_checkpoint") -> str:
    return generate_caption(image, checkpoint_path=checkpoint_path)
