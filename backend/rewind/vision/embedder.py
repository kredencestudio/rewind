"""Turn images and text into vectors in one shared space, using OpenCLIP."""

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

DIMENSIONS = 512  # must match frames.embedding in the schema


class ClipEmbedder:
    def __init__(self, model: str, weights: str, batch_size: int = 32):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Stored with every vector, so results from two models are never mixed.
        self.name = f"{model}/{Path(weights).stem if Path(weights).is_file() else weights}"
        self.batch_size = batch_size
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model, pretrained=weights, device=self.device
        )
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(model)

    @torch.inference_mode()
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        batch = torch.stack([self._preprocess(image) for image in images]).to(self.device)
        return self._finish(self._model.encode_image(batch))

    @torch.inference_mode()
    def embed_text(self, text: str) -> np.ndarray:
        return self._finish(self._model.encode_text(self._tokenizer([text]).to(self.device)))[0]

    @staticmethod
    def _finish(vectors: torch.Tensor) -> np.ndarray:
        """Scale to length 1, so that cosine similarity compares direction only."""
        if vectors.shape[1] != DIMENSIONS:
            raise ValueError(f"model gives {vectors.shape[1]} numbers, schema holds {DIMENSIONS}")
        return torch.nn.functional.normalize(vectors.float(), dim=1).cpu().numpy()
