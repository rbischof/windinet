"""Wan2.2-TI2V-5B wind model of the DPA paper (arXiv 2611.31651).

Wan2.2-TI2V-5B with a DPA-finetuned VAE (encoder + decoder) and a fully finetuned DiT, conditioned like WinDiNet:
  - the conditioning frame (u = inlet speed on the fluid cells, v = 0, b = +1 fluid / -1 building; u, v divided by
    mag_cap_mps) is encoded to the VAE's posterior mean and held clean at timestep 0 as latent frame 0;
  - the scalars (inlet speed, field size) are embedded by a ScalarEmbedding whose tokens overwrite positions
    1..n of the empty-prompt umT5 embedding (its zero padding).
Sampling: UniPC with flow shift 3.48, no guidance; fp32 weights under bf16 autocast, as in the paper's evaluation.

Files (subfolder dpa-wan2.2/ of the Hub repo): transformer/ and vae/ (diffusers format), scalar_embedding.safetensors,
prompt_embedding.safetensors (the empty prompt's umT5 embedding, so the 11 GB text encoder is not needed).
"""

import numpy as np
import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from safetensors.torch import load_file

from windinet.checkpoints import HF_REPO, hub_file
from windinet.config import ScalarConditioningConfig
from windinet.scalar_embeddings import ScalarEmbedding

SUBFOLDER = "dpa-wan2.2"
FLOW_SHIFT = 3.48  # exp(1.25): the training noise levels were sigmoid(N(1.25, 1))


class WanWindModel:
    """predict(bmask, inlet_speed, field_size, seed) -> RGB video [T, H, W, 3] in [0, 1] (frame 0 = conditioning)."""

    def __init__(self, scalar_cfg: ScalarConditioningConfig, device: torch.device, repo: str = HF_REPO,
                 num_inference_steps: int = 2, num_frames: int = 113, mag_cap_mps: float = 30.0):
        if (num_frames - 1) % 4:
            raise ValueError(f"num_frames must be 4k + 1 for the Wan2.2 VAE, got {num_frames}")
        self.device, self.steps, self.num_frames, self.mag_cap = device, num_inference_steps, num_frames, mag_cap_mps
        self.transformer = WanTransformer3DModel.from_pretrained(
            repo, subfolder=f"{SUBFOLDER}/transformer", torch_dtype=torch.float32).to(device).eval()
        self.vae = AutoencoderKLWan.from_pretrained(
            repo, subfolder=f"{SUBFOLDER}/vae", torch_dtype=torch.float32).to(device).eval()
        self.scalar_emb = ScalarEmbedding(scalar_cfg)
        self.scalar_emb.load_state_dict(load_file(hub_file(f"{SUBFOLDER}/scalar_embedding.safetensors", repo)))
        self.scalar_emb = self.scalar_emb.to(device).eval()
        self.prompt_embeds = load_file(hub_file(f"{SUBFOLDER}/prompt_embedding.safetensors", repo))["prompt_embeds"]
        self.prompt_embeds = self.prompt_embeds.to(device)
        c = self.vae.config
        self.latents_mean = torch.tensor(c.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.latents_std = torch.tensor(c.latents_std, device=device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def __call__(self, bmask: np.ndarray, inlet_speed: float, field_size: float, seed: int) -> np.ndarray:
        dev = self.device
        fluid = torch.from_numpy(~bmask).float()
        u0 = (torch.tensor(inlet_speed, dtype=torch.float32) / self.mag_cap * fluid).clamp(-1.0, 1.0)
        x = torch.stack([u0, torch.zeros_like(fluid), fluid * 2 - 1])[None, :, None].to(dev)   # [1, 3, 1, H, W]
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            mu = self.vae.encode(x).latent_dist.mode()
        # the DiT was trained on latents stored in fp16
        z0 = ((mu.float() - self.latents_mean) / self.latents_std).half().float()

        with torch.autocast(dev.type, dtype=torch.bfloat16):
            tokens = self.scalar_emb(torch.tensor([[inlet_speed, field_size]], device=dev))
        n = tokens.shape[1]
        emb = torch.cat([self.prompt_embeds[:, :1], tokens.to(self.prompt_embeds.dtype),
                         self.prompt_embeds[:, 1 + n:]], 1)

        sch = UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=FLOW_SHIFT,
                                      num_train_timesteps=1000, solver_order=2, final_sigmas_type="zero")
        sch.set_timesteps(self.steps, device=dev)
        shape = (1, z0.shape[1], (self.num_frames - 1) // 4 + 1, *z0.shape[3:])
        z = torch.randn(shape, device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
        _, p_h, p_w = self.transformer.config.patch_size
        per_frame = (shape[3] // p_h) * (shape[4] // p_w)
        for t in sch.timesteps:
            z[:, :, :1] = z0
            # per-token timesteps sigma * 1000 (sigma = t / 1000, rounded as in the evaluation), 0 on the conditioning frame
            ts = (t.float() / 1000.0 * 1000.0).view(1, 1).expand(1, shape[2] * per_frame).clone()
            ts[:, :per_frame] = 0.0
            # no autocast weight cache: bf16 copies of the 5B fp32 weights would add 10 GB
            with torch.autocast(dev.type, dtype=torch.bfloat16, cache_enabled=False):
                v = self.transformer(hidden_states=z, timestep=ts, encoder_hidden_states=emb, return_dict=False)[0]
            z = sch.step(v.float(), t, z, return_dict=False)[0]
        z[:, :, :1] = z0

        with torch.autocast(dev.type, dtype=torch.bfloat16):
            y = self.vae.decode(z * self.latents_std + self.latents_mean, return_dict=False)[0]
        rgb = (y.float()[0].clamp(-1.0, 1.0) / 2 + 0.5).permute(1, 2, 3, 0)            # [T, H, W, 3]
        return rgb.cpu().numpy()
