"""CLIPScore (prompt match) and DINOv2 similarity (same character / same clip).

The metric models are the ones used for the original baseline calibration, so new numbers are
directly comparable with eval/baseline_calibration.json.
"""
import itertools

import torch
import torch.nn.functional as F

CLIP_MODEL = "openai/clip-vit-base-patch32"
DINO_MODEL = "facebook/dinov2-small"

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


def _tensor(x):
    # some transformers versions return an output object instead of a tensor
    return x if torch.is_tensor(x) else x.pooler_output


def _clip():
    if "clip" not in _cache:
        from transformers import CLIPModel, CLIPProcessor
        _cache["clip"] = (CLIPModel.from_pretrained(CLIP_MODEL).to(DEV).eval(),
                          CLIPProcessor.from_pretrained(CLIP_MODEL))
    return _cache["clip"]


def _dino():
    if "dino" not in _cache:
        from transformers import AutoImageProcessor, AutoModel
        _cache["dino"] = (AutoModel.from_pretrained(DINO_MODEL).to(DEV).eval(),
                          AutoImageProcessor.from_pretrained(DINO_MODEL))
    return _cache["dino"]


@torch.no_grad()
def clip_scores(images, prompts):
    """CLIP cosine similarity x100 between each image and its prompt (higher is better)."""
    model, proc = _clip()
    inp = proc(text=prompts, images=images, return_tensors="pt",
               padding=True, truncation=True, max_length=77).to(DEV)
    ie = F.normalize(_tensor(model.get_image_features(pixel_values=inp["pixel_values"])), dim=-1)
    te = F.normalize(_tensor(model.get_text_features(input_ids=inp["input_ids"],
                                                     attention_mask=inp["attention_mask"])), dim=-1)
    return (100 * (ie * te).sum(-1)).tolist()


@torch.no_grad()
def dino_embed(images, batch=16):
    """L2-normalised DINOv2 CLS embeddings, one row per image."""
    model, proc = _dino()
    out = []
    for i in range(0, len(images), batch):
        inp = proc(images=images[i:i + batch], return_tensors="pt").to(DEV)
        out.append(F.normalize(model(**inp).last_hidden_state[:, 0], dim=-1).cpu())
    return torch.cat(out)


def mean_pairwise(emb) -> float | None:
    """Mean cosine similarity over all pairs of rows of a normalised embedding matrix."""
    if len(emb) < 2:
        return None
    sims = [float(emb[i] @ emb[j]) for i, j in itertools.combinations(range(len(emb)), 2)]
    return sum(sims) / len(sims)


def identity_sim(images):
    """Mean pairwise DINOv2 cosine similarity across images of one character (higher = more consistent)."""
    if len(images) < 2:
        return None
    return mean_pairwise(dino_embed(images))


def temporal_consistency(frames, embed=None) -> dict:
    """How stable one animated clip is: DINOv2 similarity of consecutive frames, and of every
    frame to the first one (drift)."""
    if len(frames) < 2:
        return {"consecutive": None, "to_first": None}
    emb = (embed or dino_embed)(frames)
    consec = [float(emb[i] @ emb[i + 1]) for i in range(len(emb) - 1)]
    first = [float(emb[0] @ emb[i]) for i in range(1, len(emb))]
    return {"consecutive": sum(consec) / len(consec), "to_first": sum(first) / len(first)}
