from functools import lru_cache
from pathlib import Path
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from fastembed import TextEmbedding
from PIL import Image


@lru_cache(maxsize=1)
def get_text_embedder() -> TextEmbedding:
    return TextEmbedding(model_name="BAAI/bge-small-en-v1.5")


@lru_cache(maxsize=1)
def get_clip_model():
    device = "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    return model, preprocess, tokenizer, device


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    embedder = get_text_embedder()
    vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms


def embed_images_clip(image_paths: list[str | Path]) -> np.ndarray:
    if not image_paths:
        return np.empty((0, 512), dtype=np.float32)
    model, preprocess, _, device = get_clip_model()
    tensors = []
    for p in image_paths:
        with Image.open(p) as img:
            tensors.append(preprocess(img.convert("RGB")))
    batch = torch.stack(tensors).to(device)
    with torch.inference_mode():
        feats = model.encode_image(batch).float()
        feats = F.normalize(feats, dim=-1).cpu().numpy().astype(np.float32)
    return feats


def embed_query_clip(query: str) -> np.ndarray:
    model, _, tokenizer, device = get_clip_model()
    tokens = tokenizer([query]).to(device)
    with torch.inference_mode():
        feats = model.encode_text(tokens).float()
        feats = F.normalize(feats, dim=-1).cpu().numpy().astype(np.float32)
    return feats[0]
