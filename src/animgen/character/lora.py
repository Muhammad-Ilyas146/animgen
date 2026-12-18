"""DreamBooth-style LoRA for one character (the "DreamBooth" stage of the project).

A small LoRA on the UNet attention layers is taught that a rare trigger word plus the
character description means *these* reference images. The trigger is then put into every
shot prompt with that character (keyframes.prompting.build_shot_prompt).

Kept deliberately small so it trains on a free GPU in minutes and on CPU in under an hour:
latents and the text embedding are computed once, horizontal flips double the data.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import ImageOps


@dataclass
class LoraTrainConfig:
    rank: int = 8
    steps: int = 400
    lr: float = 1e-4
    resolution: int = 512
    seed: int = 0
    flip: bool = True
    target_modules: tuple = ("to_k", "to_q", "to_v", "to_out.0")


def trigger_word(char_id: str) -> str:
    """Rare, character-specific word ('zq' + id) so two characters never share a trigger."""
    return f"zq{char_id.replace('_', '')}"


def instance_prompt(sb, char) -> str:
    return f"{sb.style}, {trigger_word(char.id)} {char.appearance}"


def _to_tensor(img, res):
    img = img.convert("RGB").resize((res, res))
    a = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)
    return a.permute(2, 0, 1)


@torch.no_grad()
def _encode(pipe, images, prompt, cfg):
    dtype = pipe.vae.dtype
    pix = [_to_tensor(im, cfg.resolution) for im in images]
    if cfg.flip:
        pix += [_to_tensor(ImageOps.mirror(im), cfg.resolution) for im in images]
    pix = torch.stack(pix).to(pipe.device, dtype)
    latents = pipe.vae.encode(pix).latent_dist.sample() * pipe.vae.config.scaling_factor
    ids = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(pipe.device)
    text = pipe.text_encoder(ids)[0]
    return latents.float(), text


def train_character_lora(pipe, images, prompt, out_dir, cfg: LoraTrainConfig | None = None,
                         adapter_name="character", log_every=50) -> dict:
    """Train a LoRA on `images` for `prompt`, save it to out_dir, and leave the pipeline's
    UNet exactly as it was (the adapter is deleted after saving)."""
    from diffusers import DDPMScheduler
    from peft import LoraConfig

    cfg = cfg or LoraTrainConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)

    latents, text = _encode(pipe, images, prompt, cfg)
    sched = DDPMScheduler.from_config(pipe.scheduler.config)
    unet = pipe.unet
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=cfg.rank, lora_alpha=cfg.rank, init_lora_weights="gaussian",
                                target_modules=list(cfg.target_modules)), adapter_name=adapter_name)
    unet.set_adapter(adapter_name)
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:              # train LoRA weights in fp32 even if the UNet is fp16
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-2)
    unet.train()

    losses, t0 = [], time.time()
    gen = torch.Generator("cpu").manual_seed(cfg.seed)
    udtype = next(p for p in unet.parameters() if not p.requires_grad).dtype
    for step in range(cfg.steps):
        i = int(torch.randint(len(latents), (1,), generator=gen))
        x0 = latents[i:i + 1]
        noise = torch.randn(x0.shape, generator=gen).to(x0.device)
        t = torch.randint(0, sched.config.num_train_timesteps, (1,), generator=gen).to(x0.device)
        noisy = sched.add_noise(x0, noise, t)
        if sched.config.prediction_type == "v_prediction":
            target = sched.get_velocity(x0, noise, t)
        else:
            target = noise
        with torch.autocast(pipe.device.type, enabled=udtype == torch.float16):
            pred = unet(noisy.to(udtype), t, text.to(udtype)).sample
        loss = F.mse_loss(pred.float(), target.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"  lora {adapter_name} step {step + 1}/{cfg.steps} "
                  f"loss {np.mean(losses[-log_every:]):.4f} ({time.time() - t0:.0f}s)", flush=True)

    unet.eval()
    unet.save_lora_adapter(str(out_dir), adapter_name=adapter_name)
    others = [n for n in getattr(unet, "peft_config", {}) if n != adapter_name]
    if others:                    # keep other characters' adapters loaded
        unet.delete_adapters(adapter_name)
    else:                         # remove the LoRA layers entirely
        unet.unload_lora()
    unet.requires_grad_(False)

    window = max(1, cfg.steps // 10)
    info = {"prompt": prompt, "n_images": len(images), "config": asdict(cfg),
            "seconds": round(time.time() - t0, 1),
            "loss_first": float(np.mean(losses[:window])) if losses else math.nan,
            "loss_last": float(np.mean(losses[-window:])) if losses else math.nan}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2))
    return info


def load_character_loras(pipe, lora_dirs: dict) -> None:
    """Load saved LoRAs into the pipeline's UNet, one adapter per character id."""
    for cid, d in lora_dirs.items():
        pipe.unet.load_lora_adapter(str(d), weight_name="pytorch_lora_weights.safetensors",
                                    adapter_name=cid, prefix=None)


def use_characters(pipe, char_ids, scale=1.0) -> None:
    """Activate the LoRAs of the characters in a shot; none for shots without characters."""
    loaded = set(pipe.unet.peft_config) if getattr(pipe.unet, "peft_config", None) else set()
    active = [c for c in char_ids if c in loaded]
    if not active:
        if loaded:
            pipe.unet.disable_adapters()
        return
    pipe.unet.enable_adapters()
    pipe.unet.set_adapters(active, weights=[scale] * len(active))
