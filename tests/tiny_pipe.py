"""A tiny, randomly initialised Stable Diffusion pipeline for offline tests.

Same architecture types as SD 1.5 (UNet with cross-attention, VAE, CLIP text encoder), a few
thousand times smaller, so every stage of the pipeline runs on CPU in seconds. Outputs are
noise: these tests check the plumbing, not image quality.
"""
import gzip
import json
from pathlib import Path

import torch


def clip_tokenizer(tmp: Path):
    """CLIP's real BPE tokenizer: from open_clip's bundled vocab if installed (works offline),
    else downloaded from the Hub."""
    from transformers import CLIPTokenizer
    try:
        import open_clip
        from open_clip.tokenizer import bytes_to_unicode
    except ImportError:
        return CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    bpe = Path(open_clip.__file__).parent / "bpe_simple_vocab_16e6.txt.gz"
    merges = gzip.open(bpe).read().decode("utf-8").split("\n")[1:49152 - 256 - 2 + 1]
    merges = [tuple(m.split()) for m in merges]
    vocab = list(bytes_to_unicode().values())
    vocab = vocab + [v + "</w>" for v in vocab] + ["".join(m) for m in merges]
    vocab += ["<|startoftext|>", "<|endoftext|>"]
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "vocab.json").write_text(json.dumps({v: i for i, v in enumerate(vocab)}))
    (tmp / "merges.txt").write_text("#version: 0.2\n" + "\n".join(" ".join(m) for m in merges))
    return CLIPTokenizer(str(tmp / "vocab.json"), str(tmp / "merges.txt"),
                         pad_token="<|endoftext|>", model_max_length=77)


def tiny_pipe(tmp: Path):
    from diffusers import (AutoencoderKL, PNDMScheduler, StableDiffusionPipeline,
                           UNet2DConditionModel)
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(16, 32), layers_per_block=1, sample_size=8, in_channels=4,
        out_channels=4, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16,
        attention_head_dim=4, norm_num_groups=8)
    vae = AutoencoderKL(block_out_channels=(16, 32), in_channels=3, out_channels=3,
                        down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4,
                        norm_num_groups=8)
    tok = clip_tokenizer(tmp / "tok")
    text = CLIPTextModel(CLIPTextConfig(hidden_size=16, intermediate_size=32,
                                        num_attention_heads=2, num_hidden_layers=2,
                                        vocab_size=len(tok), max_position_embeddings=77,
                                        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                                        pad_token_id=tok.pad_token_id))
    sched = PNDMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                          skip_prk_steps=True, steps_offset=1)
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text, tokenizer=tok, unet=unet,
                                   scheduler=sched, safety_checker=None, feature_extractor=None,
                                   requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe
