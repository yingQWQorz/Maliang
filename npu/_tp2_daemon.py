# -*- coding: utf-8 -*-
"""Persistent 2-card TP=2 generation daemon for Qwen-Image-2.1-Turbo int8.

Bypasses the ComfyUI server/executor: loads TE (rank0), VAE (rank0) and the
int8 DiT (both ranks, tensor-parallel across the 2 NPUs) once, then serves
generation jobs over HTTP (default 127.0.0.1:8192).

Endpoints:
  GET  /system_stats            -> health (ComfyUI-compatible enough for scheduler)
  GET  /health, /tp2/status     -> detailed status
  POST /tp2/generate            -> {"task_id": str, "plan": {...}} enqueue
  GET  /tp2/result/<task_id>    -> {"status": queued|running|done|error, ...}
  GET  /view?filename=&...      -> serve generated PNG from ComfyUI/output
  GET  /history/<anything>      -> {} (ComfyUI-compatible no-op for polling)

Run with: torchrun --nproc_per_node=2 --master_port=29520 _tp2_daemon.py
"""
import os
import sys
import gc
import io
import json
import math
import time
import queue
import uuid
import traceback
import threading
import contextlib
import contextvars
from urllib.parse import urlparse, parse_qs, unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/data/cxh/ComfyUI")
sys.path.insert(0, "/data/cxh/test")

import numpy as np
import torch
import torch_npu
import torch.distributed as dist
import torch.nn.functional as F

# --- init distributed first (small footprint), then model stack -----------------
if "RANK" not in os.environ:
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "2")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29520")
dist.init_process_group("hccl", init_method="env://")
RANK = dist.get_rank()
WORLD = dist.get_world_size()
assert WORLD == 2, f"TP=2 daemon requires world_size=2, got {WORLD}"
torch.npu.set_device(RANK)
DEV = torch.device("npu", RANK)

# [JIT-FIX 2026-12-27] CANN's ACL single-op path compiles every distinct op
# shape as a GE "online graph" (CompileOp, ~180ms each even for Identity,
# 1-17s on a real cold compile).  With jit_compile=False the same ops use the
# prebuilt operator binaries shipped in the CANN opp package, so no JIT / no
# persistent compile cache / no warm-up is needed.  Opt-in via TP2_JIT_COMPILE=0;
# default keeps the historical behaviour so this can be rolled back instantly.
if os.environ.get("TP2_JIT_COMPILE", "1") == "0":
    try:
        torch.npu.set_compile_mode(jit_compile=False)
        print(f"[tp2d r{RANK}] jit_compile=False (built-in op binaries), "
              f"is_jit_compile_false={torch.npu.is_jit_compile_false()}", flush=True)
    except Exception as _e:
        print(f"[tp2d r{RANK}] jit_compile=False FAILED: {_e!r}", flush=True)

# Production int8 patches (same as _start_comfyui_singlecard_prod.sh)
import int8_backend_patch  # noqa: F401  custom int8 GEMM + fp16 manual cast
import _te_singlecard_patch  # noqa: F401  TE on current visible device
import _skip_vision_tokens_patch  # noqa: F401  L2 single-ref vision skip
import int8_bridge_module as ib  # noqa: F401  for NZ cache purge on swap

import comfy.cli_args as _cli
# mirror production flags: --gpu-only --fp16-unet --fp16-vae
_cli.args.gpu_only = True
_cli.args.fp16_unet = True
_cli.args.fp16_vae = True

import comfy.sd
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.ops
import comfy.quant_ops
import comfy.model_management as mm
from comfy.k_diffusion import sampling as ksampling
from comfy.ldm.qwen_image21 import model as q21
from comfy_extras.nodes_qwen import TextEncodeQwenImage21

# CANN-safe patchify (stock 9-D permute fails Transpose tiling on Ascend);
# required for multi-image vision paths (inpaint image_1+image_2, >=2 refs).
import _qwen_vl_patchify_patch
_qwen_vl_patchify_patch.install()

PORT = int(os.environ.get("TP2_PORT", "8192"))
ROOT = "/data/cxh/ComfyUI/models"
DIT = ROOT + "/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors"
TE = ROOT + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
VAE_PATH = ROOT + "/vae/texture_fix_vae_for_qwen_image_2.1_bf16.safetensors"
LORA_DIR = ROOT + "/loras"
INPUT_DIR = "/data/cxh/ComfyUI/input"
OUTPUT_DIR = "/data/cxh/ComfyUI/output"
SAVE_PREFIX = "HuidaMaliang"

DEFAULT_NEG = "低质量，模糊，畸形手指，多余肢体，五官崩坏，水印，丑陋，阴暗，多人"
TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]

# warm sizes: official 7 recommendations + 1024 fast tier
ALL_WARM_SIZES = [
    (1024, 1024),
    (2048, 2048), (2400, 1792), (1792, 2400),
    (2528, 1696), (1696, 2528), (2752, 1536), (1536, 2752),
]


def log(msg):
    print(f"[tp2d r{RANK} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- TP sharding (same as _direct_tp2.py) --------------------------------------
D_MODEL, FF, H_HEADS = 4096, 12288, 32
H_HALF = H_HEADS // 2
GATE_HALF = FF // 2

_TP_ROLE = contextvars.ContextVar("tp_role", default=None)
_SHARD_CACHE = {}


@contextlib.contextmanager
def tp_role(role):
    tok = _TP_ROLE.set(role)
    try:
        yield
    finally:
        _TP_ROLE.reset(tok)


def get_shard(weight, scale, role):
    key = (weight.data_ptr(), scale.data_ptr(), role, RANK)
    hit = _SHARD_CACHE.get(key)
    if hit is not None:
        return hit
    if role == "qkv":
        w = weight[RANK * (D_MODEL // 2):(RANK + 1) * (D_MODEL // 2)].contiguous()
        s = scale[RANK * (D_MODEL // 2):(RANK + 1) * (D_MODEL // 2)].contiguous()
    elif role == "gate_up":
        a = weight[RANK * GATE_HALF:(RANK + 1) * GATE_HALF]
        b = weight[FF + RANK * GATE_HALF:FF + (RANK + 1) * GATE_HALF]
        w = torch.cat([a, b], dim=0).contiguous()
        sa = scale[RANK * GATE_HALF:(RANK + 1) * GATE_HALF]
        sb = scale[FF + RANK * GATE_HALF:FF + (RANK + 1) * GATE_HALF]
        s = torch.cat([sa, sb], dim=0).contiguous()
    elif role == "k_half":
        k = weight.shape[1] // 2
        w = weight[:, RANK * k:(RANK + 1) * k].contiguous()
        s = scale
    else:
        raise ValueError(role)
    _SHARD_CACHE[key] = (w, s)
    return w, s


_orig_int8_linear = None
_HOOKS_INSTALLED = False


def tp_int8_linear(x, weight, weight_scale, **kwargs):
    role = _TP_ROLE.get()
    if role is None:
        return _orig_int8_linear(x, weight, weight_scale, **kwargs)
    w, s = get_shard(weight, weight_scale, role)
    out = _orig_int8_linear(x, w, s, **kwargs)
    if role == "k_half":
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
    return out


def install_tp_hooks_once():
    global _orig_int8_linear, _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    import comfy_kitchen.backends.ascend as asc
    import comfy_kitchen.backends.eager.quantization as eq
    _orig_int8_linear = asc.int8_linear
    asc.int8_linear = tp_int8_linear
    eq.int8_linear = tp_int8_linear
    from comfy_kitchen.registry import registry
    orig_get = registry.get_implementation

    def tp_get_implementation(operation, **kwargs):
        if operation in ("int8_linear", "int8_linear_tiled_weight") and _TP_ROLE.get() is not None:
            return tp_int8_linear
        return orig_get(operation, **kwargs)

    registry.get_implementation = tp_get_implementation
    _HOOKS_INSTALLED = True


def patch_model_tp(diff):
    """Bind TP-aware attention / MLP forwards to the given diffusion model."""

    def tp_attn_forward(self, x, pe, attn_fn, prefix_len, transformer_options={}):
        B, N, _ = x.shape
        with tp_role("qkv"):
            q = self.to_q(x).view(B, N, H_HALF, -1)
            k = self.to_k(x).view(B, N, H_HALF, -1)
            v = self.to_v(x).view(B, N, H_HALF, -1)
        q_scale, _, q_stream = comfy.ops.cast_bias_weight(self.norm_q, q, offloadable=True)
        k_scale, _, k_stream = comfy.ops.cast_bias_weight(self.norm_k, k, offloadable=True)
        q, k = comfy.quant_ops.ck.rms_rope(q, k, pe, q_scale, k_scale, self.norm_q.eps)
        comfy.ops.uncast_bias_weight(self.norm_q, q_scale, None, q_stream)
        comfy.ops.uncast_bias_weight(self.norm_k, k_scale, None, k_stream)
        q = q21.AttentionTensorContainer(q)
        k = q21.AttentionTensorContainer(k)
        v = q21.AttentionTensorContainer(v)
        attn_out = attn_fn(q, k, v, H_HALF, preferred_attention=self.comfy_attention)
        with tp_role("k_half"):
            return self.to_out[0](attn_out)  # all_reduce inside tp_int8_linear

    def tp_mlp_forward(self, x):
        with tp_role("gate_up"):
            y = self.gate_up(x)
        with tp_role("k_half"):
            return comfy.ops.linear_input_act(self.out, y, "swiglu")  # all_reduce inside

    for blk in diff.transformer_blocks:
        blk.attn.forward = tp_attn_forward.__get__(blk.attn, q21.Attention)
        blk.img_mlp.forward = tp_mlp_forward.__get__(blk.img_mlp, q21.SwiGLUFeedForward)


# ---- model holder (lazy/same-style reuse, reload on LoRA switch) ---------------
class DitHolder:
    def __init__(self):
        self.model = None
        self.key = None  # None or (file, strength)
        self.load_sec = 0.0

    def switch(self, lora):
        """Ensure loaded model matches lora spec. Returns (changed, seconds)."""
        if lora and lora.get("file"):
            key = (str(lora["file"]), round(float(lora.get("strength", 0.8)), 4))
        else:
            key = None
        if self.model is not None and self.key == key:
            return False, 0.0
        t0 = time.time()
        self._free()
        model = comfy.sd.load_diffusion_model(DIT, model_options={})
        if key is not None:
            lora_path = os.path.join(LORA_DIR, key[0])
            lora_sd = comfy.utils.load_torch_file(lora_path)
            model, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, key[1], 0.0)
            log(f"applied lora {key[0]} strength={key[1]}")
        mm.load_model_gpu(model)
        diff = model.model.diffusion_model
        install_tp_hooks_once()
        patch_model_tp(diff)
        self.model = model
        self.key = key
        self.load_sec = time.time() - t0
        log(f"DiT loaded key={key} in {self.load_sec:.2f}s blocks={len(diff.transformer_blocks)}")
        return True, self.load_sec

    def _free(self):
        if self.model is None:
            return
        try:
            self.model.unpatch_model()
        except Exception:
            pass
        try:
            import comfy.model_patcher as mp
            mp.cleanup_models()
        except Exception:
            pass
        self.model = None
        _SHARD_CACHE.clear()
        ib._WEIGHT_NZ_CACHE.clear()
        gc.collect()
        try:
            mm.soft_empty_cache()
            torch.npu.empty_cache()
        except Exception:
            pass


# ---- global runtime state (rank0 owns HTTP + TE + VAE) ------------------------
CLIP = None
VAE = None
HOLDER = DitHolder()

TASKS = {}
TASKS_LOCK = threading.Lock()
PENDING = queue.Queue()
CURRENT = {"task_id": None, "stage": "idle"}
WARM_PENDING = []     # list[(w, h)] waiting to warm
WARMED = set()        # set[(w, h)]
STATE_LOCK = threading.Lock()
STOP_FLAG = {"stop": False}


class WarmAborted(Exception):
    """Raised on both ranks when a real job arrives while a warmup task is running."""


def warm_abort_flag():
    """Both ranks: True if rank0 already has a real queued job waiting.

    all_reduce(MAX) keeps the decision identical on both ranks so the TP=2
    sampler can be interrupted without desynchronising HCCL collectives.
    """
    try:
        n = PENDING.unfinished_tasks if RANK == 0 else 0
    except Exception:
        n = 0
    t = torch.tensor([1 if n > 0 else 0], dtype=torch.int32, device=DEV)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item()) > 0


def to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu")
    if isinstance(obj, list):
        return [to_cpu(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu(x) for x in obj)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    return obj


# ---- image / mask preprocessing (mirror workflow.js + ComfyUI nodes) ----------
def load_rgb_tensor(filename):
    """Load an image from ComfyUI input dir as [1,H,W,C] float32 0..1 (LoadImage)."""
    from PIL import Image, ImageOps
    path = os.path.join(INPUT_DIR, str(filename))
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    arr = np.asarray(im).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr))[None, ...]


def grow_mask(mask, expand, tapered_corners=True):
    import scipy.ndimage
    c = 0 if tapered_corners else 1
    kernel = np.array([[c, 1, c], [1, 1, 1], [c, 1, c]])
    m3 = mask.reshape((-1, mask.shape[-2], mask.shape[-1]))
    out = []
    for m in m3:
        output = m.cpu().numpy()
        for _ in range(abs(int(expand))):
            if expand < 0:
                output = scipy.ndimage.grey_erosion(output, footprint=kernel)
            else:
                output = scipy.ndimage.grey_dilation(output, footprint=kernel)
        out.append(torch.from_numpy(output))
    return torch.stack(out, dim=0)


def blur_image_mask(image, blur_radius=3, sigma=1.2):
    """ComfyUI ImageBlur node math (gaussian kernel conv2d, reflect pad)."""
    is_img = image.ndim == 4
    x = image.movedim(-1, 1) if is_img else image.unsqueeze(1)
    x = x.to(DEV).contiguous()
    channels = x.shape[1]
    r = int(blur_radius)
    ks = r * 2 + 1
    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-1, 1, ks, device=DEV),
        torch.linspace(-1, 1, ks, device=DEV), indexing="ij")
    d = torch.sqrt(grid_x * grid_x + grid_y * grid_y)
    g = torch.exp(-(d * d) / (2.0 * sigma * sigma))
    kernel = (g / g.sum()).to(dtype=x.dtype).repeat(channels, 1, 1).unsqueeze(1)
    padded = F.pad(x, (r, r, r, r), "reflect")
    blurred = F.conv2d(padded, kernel, padding=ks // 2, groups=channels)[:, :, r:-r, r:-r]
    return (blurred.movedim(1, -1) if is_img else blurred.squeeze(1)).cpu()


def prepare_inpaint_assets(plan_inp):
    """Shared inpaint preprocessing: orig resized /32, grown binary mask, blurred position map."""
    from comfy_extras.nodes_post_processing import scale_to_multiple_cover, scale_match_size
    orig = load_rgb_tensor(plan_inp["image"])            # [1,H,W,C]
    mask_rgb = load_rgb_tensor(plan_inp["mask"])         # [1,H,W,C]
    orig_r = scale_to_multiple_cover(orig, 32, "bicubic")
    h, w = int(orig_r.shape[1]), int(orig_r.shape[2])

    mask = mask_rgb[:, :, :, 0]                          # ImageToMask channel=red -> [1,H,W]
    mask_t = (mask > 0.1).float()                        # ThresholdMask value=0.1
    grow = int(plan_inp.get("grow", 2))
    if grow != 0:
        mask_t = grow_mask(mask_t, grow, tapered_corners=True)   # GrowMask expand=grow
    blurred = blur_image_mask(mask_t, blur_radius=3, sigma=1.2)  # ImageBlur
    mask_img = blurred.reshape((-1, 1, blurred.shape[-2], blurred.shape[-1])).movedim(1, -1).expand(-1, -1, -1, 3)
    mask_matched = scale_match_size(mask_img, orig_r, "bicubic", "center")  # ResizeImageMaskNode match size
    return orig_r, mask_t, mask_matched, w, h


def prepare_inpaint_images(plan_inp):
    """Native v3 path: image_1 = orig, image_2 = blurred position map."""
    orig_r, _mask_t, mask_pos, w, h = prepare_inpaint_assets(plan_inp)
    images = {"image_1": orig_r, "image_2": mask_pos}
    for i, fn in enumerate(plan_inp.get("extra_refs") or []):
        images[f"image_{i + 3}"] = load_rgb_tensor(fn)
    return images, w, h


def prepare_img2img_image(plan_ii):
    from comfy.utils import common_upscale
    img = load_rgb_tensor(plan_ii["image"])  # [1,H,W,C]
    ew, eh = int(plan_ii["width"]), int(plan_ii["height"])
    samples = img.movedim(-1, 1)
    up = common_upscale(samples, ew, eh, "lanczos", "center").movedim(1, -1)
    return up


def te_encode(prompt, negative, resolution, images):
    """Run TextEncodeQwenImage21 on rank0 with clip+vae -> cond structures + latent."""
    imgs_dev = {k: v.to(DEV, dtype=torch.float32) for k, v in (images or {}).items()}
    with torch.inference_mode():
        out = TextEncodeQwenImage21.execute(
            clip=CLIP, prompt=prompt, negative_prompt=negative,
            vae=VAE, resolution=int(resolution), images=imgs_dev)
        pos, neg, latent_dict = out[0], out[1], out[2]
        torch.npu.synchronize()
    return pos, neg, latent_dict["samples"]


def prepare_job(plan):
    """Rank0 only: build conditioning (dynamic TE) + initial latent. Heavy part."""
    t0 = time.time()
    mode = plan.get("mode", "txt2img")
    is_warm = bool(plan.get("_warm"))
    if is_warm:
        prompt = str(plan.get("prompt", "warmup"))
        negative = str(plan.get("negative_prompt", DEFAULT_NEG))
        images = {}
        res = int(plan.get("resolution", 1024))
        pos, neg, _ = te_encode(prompt, negative, res, {})
        w, h = int(plan["width"]), int(plan["height"])
        latent = torch.zeros((1, 64, h // 16, w // 16), dtype=torch.float32)
        return {"positive": to_cpu(pos), "negative": to_cpu(neg),
                "latent": to_cpu(latent), "extra": {"width": w, "height": h, "mode": "warm"},
                "timing": {"te": time.time() - t0}}
    timing = {}
    if mode == "inpaint":
        inp = plan["inpaint"]
        # strategy:
        #   noisemask (default, legacy production scheme): VAEEncodeForInpaint-style init
        #     + latent noise mask -> unmasked pixels stay the original, only mask is redrawn.
        #   native: empty latent, full denoise, position map image_2 only (v3 graph).
        strategy = str(inp.get("strategy") or "native")
        vision = bool(inp.get("vision", True))
        if strategy == "native":
            vision = True
        t_pp = time.time()
        orig_r, mask_t, mask_pos, w, h = prepare_inpaint_assets(inp)
        images = {}
        if vision:
            images["image_1"] = orig_r
            images["image_2"] = mask_pos
        base_slot = 3 if vision else 1
        for i, fn in enumerate(inp.get("extra_refs") or []):
            images[f"image_{i + base_slot}"] = load_rgb_tensor(fn)
        noise_mask = None
        latent = None
        blend_alpha = None
        if strategy != "native":
            # core mask = what the user painted (threshold + grow).
            # gen mask = core dilated by `pad` px: the sampler regenerates a slightly larger
            # region so latent-boundary speckles land in the padding ring, which is discarded
            # by the final composite -> clean border.
            core_mask = mask_t
            pad = inp.get("pad")
            pad = 32 if pad is None else max(0, int(pad))
            gen_mask = grow_mask(core_mask, pad, tapered_corners=True) if pad > 0 else core_mask
            # VAEEncodeForInpaint: fill masked pixels with 0.5 grey, encode rest of the original
            with torch.inference_mode():
                m = (1.0 - gen_mask.round()).unsqueeze(-1)
                px = (orig_r - 0.5) * m + 0.5
                latent = VAE.encode(px)
            torch.npu.synchronize()
            noise_mask = gen_mask.reshape(1, 1, h, w).float()
            # feathered alpha from the CORE mask: outside stays pixel-exact original,
            # boundary blends smoothly over the feather radius
            fe = inp.get("feather")
            fr, fs = (12, 6.0) if fe is None else (int(fe), max(0.5, float(fe) / 2.0))
            if fr > 0:
                blend_alpha = blur_image_mask(core_mask, blur_radius=fr, sigma=fs).clamp(0.0, 1.0)
                blend_alpha = blend_alpha.reshape(1, h, w, 1).float()
            else:
                blend_alpha = core_mask.reshape(1, h, w, 1).float()
            # optional soft sampler noise mask
            mf = int(inp.get("mask_feather") or 0)
            if mf > 0:
                mfr = max(0.5, mf / 2.0)
                noise_mask = blur_image_mask(gen_mask, blur_radius=mf, sigma=mfr).clamp(0.0, 1.0).reshape(1, 1, h, w).float()
        timing["preprocess"] = time.time() - t_pp
        t_te = time.time()
        res = 0 if vision else int(plan.get("resolution", 1024) or 1024)
        pos, neg, te_latent = te_encode(plan["prompt"], plan.get("negative_prompt", DEFAULT_NEG), res, images)
        timing["te"] = time.time() - t_te
        if latent is None:
            if vision:
                latent = te_latent.to("cpu").float()
            else:
                latent = torch.zeros((1, 64, h // 16, w // 16), dtype=torch.float32)
        extra = {"width": w, "height": h, "mode": "inpaint",
                 "inpaintStrategy": strategy, "inpaintVision": vision}
        return {"positive": to_cpu(pos), "negative": to_cpu(neg), "latent": to_cpu(latent),
                "noise_mask": to_cpu(noise_mask), "blend_alpha": to_cpu(blend_alpha),
                "orig_pixels": to_cpu(orig_r) if blend_alpha is not None else None,
                "extra": extra, "timing": timing}
    if mode == "img2img":
        ii = plan["img2img"]
        t_pp = time.time()
        up = prepare_img2img_image(ii)
        with torch.inference_mode():
            latent = VAE.encode(up)  # [1,64,eh/16,ew/16]
        torch.npu.synchronize()
        t_te = time.time()
        pos, neg, _ = te_encode(plan["prompt"], plan.get("negative_prompt", DEFAULT_NEG),
                                int(plan.get("resolution", 1024)), {})
        timing["preprocess"] = t_te - t_pp
        timing["te"] = time.time() - t_te
        return {"positive": to_cpu(pos), "negative": to_cpu(neg), "latent": to_cpu(latent),
                "extra": {"width": int(ii["width"]), "height": int(ii["height"]), "mode": "img2img"},
                "timing": timing}
    # txt2img / ref
    images = {}
    for i, fn in enumerate(plan.get("refs") or []):
        images[f"image_{i + 1}"] = load_rgb_tensor(fn)
    res = int(plan.get("resolution", 1024))
    t_te = time.time()
    pos, neg, te_latent = te_encode(plan.get("prompt", ""), plan.get("negative_prompt", DEFAULT_NEG), res, images)
    timing["te"] = time.time() - t_te
    w = int(plan.get("width") or 0)
    h = int(plan.get("height") or 0)
    if w > 0 and h > 0:
        latent = torch.zeros((1, 64, h // 16, w // 16), dtype=torch.float32)
    else:
        latent = te_latent.to("cpu").float()
        w = int(latent.shape[3]) * 16
        h = int(latent.shape[2]) * 16
    extra = {"width": w, "height": h, "mode": "ref" if images else "txt2img"}
    return {"positive": to_cpu(pos), "negative": to_cpu(neg), "latent": to_cpu(latent),
            "extra": extra, "timing": timing}


# ---- sampling + decode (both ranks sample, rank0 decodes/saves) ----------------
def run_sample_and_decode(payload, plan, task_id):
    extra = payload["extra"]
    w, h = int(extra["width"]), int(extra["height"])
    mode = extra["mode"]
    t_s = time.time()
    seed = int(plan.get("seed", 0))
    sig_list = plan.get("sigmas") or TURBO_SIGMAS
    sigmas = torch.tensor([float(x) for x in sig_list], device=DEV, dtype=torch.float32)
    latent_init = payload["latent"].to(DEV, dtype=torch.float32)
    noise = comfy.sample.prepare_noise(latent_init, seed).to(DEV)
    nm = payload.get("noise_mask")
    denoise_mask = nm.to(DEV, dtype=torch.float32) if nm is not None else None
    positive = payload["positive"]
    negative = payload["negative"]

    step_times = []
    cb_state = {"t": time.time()}
    is_warm = bool(plan.get("_warm"))

    # Warmup is low priority: bail out before paying any compile cost if a real
    # job is already queued (checked on both ranks via all_reduce).
    if is_warm and warm_abort_flag():
        raise WarmAborted("real job pending before sampling")

    def cb(i, denoised, x, total):
        if is_warm and warm_abort_flag():
            raise WarmAborted("real job pending during sampling")
        torch.npu.synchronize()
        now = time.time()
        step_times.append(round(now - cb_state["t"], 3))
        cb_state["t"] = now

    with torch.inference_mode():
        samples = comfy.samplers.sample(
            HOLDER.model, noise, positive, negative, 1.0, DEV,
            comfy.samplers.KSAMPLER(ksampling.sample_euler), sigmas,
            latent_image=latent_init, denoise_mask=denoise_mask,
            callback=cb, disable_pbar=True)
    torch.npu.synchronize()
    sample_sec = time.time() - t_s

    result = {"width": w, "height": h, "stepTimes": step_times, "samplingSec": round(sample_sec, 2)}
    if is_warm and warm_abort_flag():
        # skip (possibly expensive tiled) VAE decode compilation as well
        raise WarmAborted("real job pending before decode")
    if RANK != 0:
        return result

    t_d = time.time()
    tiled = bool(plan.get("use_tiled_vae")) or max(w, h) >= 2048
    with torch.inference_mode():
        if tiled:
            latent5 = samples if samples.ndim == 5 else samples.unsqueeze(2)
            comp = VAE.spacial_compression_decode()
            imgs = VAE.decode_tiled(latent5, tile_x=512 // comp, tile_y=512 // comp,
                                    overlap=64 // comp, tile_t=64, overlap_t=8)
            if imgs.ndim == 5:
                imgs = imgs.reshape(-1, imgs.shape[-3], imgs.shape[-2], imgs.shape[-1])
        else:
            imgs = VAE.decode(samples.to(torch.float32))
    torch.npu.synchronize()
    decode_sec = time.time() - t_d
    result["tiledVae"] = tiled
    result["decodeSec"] = round(decode_sec, 2)

    if plan.get("_warm"):
        result["filename"] = None
        result["warmSize"] = f"{w}x{h}"
        return result

    px_out = imgs[0][..., :3].float().clamp(0.0, 1.0)
    ba = payload.get("blend_alpha")
    if ba is not None:
        orig_px = payload.get("orig_pixels")
        a = ba.to(device=px_out.device, dtype=px_out.dtype)
        op = orig_px.to(device=px_out.device, dtype=px_out.dtype)
        px_out = op * (1.0 - a) + px_out * a
    arr = px_out.clamp(0.0, 1.0).mul(255.0).to(torch.uint8).cpu().numpy()
    while arr.ndim > 3:
        arr = arr[0]

    # next output filename mimicking ComfyUI SaveImage counter
    with STATE_LOCK:
        max_n = -1
        try:
            for fn in os.listdir(OUTPUT_DIR):
                if fn.startswith(SAVE_PREFIX + "_") and fn.endswith("_.png"):
                    mid = fn[len(SAVE_PREFIX) + 1:-len("_.png")]
                    if mid.isdigit():
                        max_n = max(max_n, int(mid))
        except FileNotFoundError:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
        n = max_n + 1
        filename = f"{SAVE_PREFIX}_{n:05d}_.png"
    from PIL import Image
    tmp_path = os.path.join(OUTPUT_DIR, f".tmp_{task_id}.png")
    Image.fromarray(arr, mode="RGB").save(tmp_path)
    os.replace(tmp_path, os.path.join(OUTPUT_DIR, filename))
    result["filename"] = filename
    result["decodeSec"] = round(time.time() - t_d, 2)
    return result


def finish_task(task_id, status, **fields):
    with TASKS_LOCK:
        t = TASKS.get(task_id)
        if t is None:
            return
        t.update(fields)
        t["status"] = status
        t["finishedAt"] = time.time()
        if status in ("done", "error"):
            t.pop("_q", None)


# ---- background warmup helpers ------------------------------------------------
def warm_plan(w, h):
    return {
        "_warm": True,
        "prompt": "warmup",
        "negative_prompt": DEFAULT_NEG,
        "resolution": 1024,
        "steps": 8,
        "sigmas": TURBO_SIGMAS,
        "seed": 42,
        "mode": "txt2img",
        "width": w,
        "height": h,
        "refs": [],
        "lora": None,
        "use_tiled_vae": max(w, h) >= 2048,
    }


def pick_warm_task():
    with STATE_LOCK:
        if not WARM_PENDING:
            return None
        w, h = WARM_PENDING.pop(0)
    plan = warm_plan(w, h)
    key = HOLDER.key
    if key is not None:
        plan["lora"] = {"file": key[0], "strength": key[1]}
    return {"task_id": f"__warm_{w}x{h}", "plan": plan, "warm": True}


def enqueue_warm_sizes(sizes=None):
    with STATE_LOCK:
        todo = list(sizes) if sizes is not None else list(ALL_WARM_SIZES)
        for (w, h) in todo:
            if (w, h) not in WARMED and (w, h) not in WARM_PENDING:
                WARM_PENDING.append((w, h))


# ---- main loop (both ranks run in lockstep via broadcast_object_list) ---------
def worker_loop():
    global CLIP, VAE
    install_tp_hooks_once()

    # rank0 loads VAE + TE once (kept resident for dynamic prompts)
    if RANK == 0:
        t0 = time.time()
        sd_vae, meta = comfy.utils.load_torch_file(VAE_PATH, return_metadata=True)
        VAE = comfy.sd.VAE(sd=sd_vae, metadata=meta)
        VAE.first_stage_model.to(DEV, dtype=torch.float16)
        VAE.first_stage_model.eval()
        log(f"VAE loaded in {time.time() - t0:.2f}s dtype={getattr(VAE, 'vae_dtype', '?')}")
        t0 = time.time()
        CLIP = comfy.sd.load_clip(ckpt_paths=[TE], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        # force TE patcher onto rank0 device
        try:
            CLIP.patcher.load_device = DEV
        except Exception:
            pass
        log(f"TE clip loaded in {time.time() - t0:.2f}s vram_state={mm.vram_state.name}")

    # initial DiT load (no lora) on both ranks
    HOLDER.switch(None)
    dist.barrier()
    if RANK == 0:
        log("DAEMON READY waiting for jobs")

    while True:
        task = None
        if RANK == 0:
            try:
                task = PENDING.get(timeout=0.5)
            except queue.Empty:
                task = pick_warm_task()
                if task is None:
                    time.sleep(0.2)
        obj = [task]
        dist.broadcast_object_list(obj, src=0)
        task = obj[0]
        if task is None:
            if RANK == 1:
                time.sleep(0.05)
            continue
        if task.get("shutdown"):
            break

        task_id = task["task_id"]
        plan = task.get("plan") or {}
        is_warm = bool(task.get("warm") or plan.get("_warm"))
        if RANK == 0 and not is_warm:
            with TASKS_LOCK:
                if task_id in TASKS:
                    TASKS[task_id].update({"status": "running", "startedAt": time.time()})
            CURRENT["task_id"] = task_id
            CURRENT["stage"] = "loading_model"

        # 1) ensure LoRA state on both ranks (reloads DiT if style changed)
        switch_err = None
        changed, load_sec = False, 0.0
        try:
            changed, load_sec = HOLDER.switch(plan.get("lora"))
        except Exception:
            switch_err = traceback.format_exc()
            log(f"switch error: {switch_err}")
        if switch_err is None:
            dist.barrier()
        elif RANK == 0 and not is_warm:
            finish_task(task_id, "error", error="model load failed: " + switch_err)

        # 2) rank0 prepares TE cond + latent, broadcast to rank1
        payload = None
        prep_err = switch_err
        if RANK == 0:
            CURRENT["stage"] = "encoding"
            if switch_err is None:
                try:
                    payload = prepare_job(plan)
                except Exception:
                    prep_err = traceback.format_exc()
                    log(f"prepare error task={task_id}: {prep_err}")
            if payload is None and not is_warm:
                finish_task(task_id, "error", error="prepare failed: " + str(prep_err))
        bundle = [{"payload": payload, "error": prep_err}]
        dist.broadcast_object_list(bundle, src=0)
        payload = bundle[0]["payload"]
        prep_err = bundle[0]["error"]
        if payload is None:
            if RANK == 0:
                CURRENT["stage"] = "idle"
                CURRENT["task_id"] = None
                if task.get("_q"):
                    PENDING.task_done()
            try:
                gc.collect()
                torch.npu.empty_cache()
            except Exception:
                pass
            continue

        # 3) sampling + decode
        if RANK == 0:
            CURRENT["stage"] = "sampling"
        t_job = time.time()
        try:
            res = run_sample_and_decode(payload, plan, task_id)
            err = None
        except Exception:
            err = traceback.format_exc()
            log(f"sample error task={task_id}: {err}")
            res = None
        dist.barrier()  # keep both ranks aligned before next broadcast
        if RANK == 0:
            elapsed = time.time() - t_job
            if err is not None:
                if is_warm:
                    log(f"warm aborted -> serve pending job: {err.strip().splitlines()[-1][:120]}")
                    with STATE_LOCK:
                        key = (int(payload["extra"].get("width", 0)), int(payload["extra"].get("height", 0)))
                        if key not in WARMED and key not in WARM_PENDING:
                            WARM_PENDING.insert(0, key)  # retry this size when idle again
                else:
                    finish_task(task_id, "error", error="sampling failed: " + err)
            elif is_warm:
                with STATE_LOCK:
                    if "warmSize" in res:
                        ww, hh = map(int, res["warmSize"].split("x"))
                        WARMED.add((ww, hh))
                log(f"warm {res.get('warmSize')} done rounds={res.get('stepTimes')} sampling={res.get('samplingSec')}s decode={res.get('decodeSec')}s")
            else:
                meta = {
                    "filename": res.get("filename"),
                    "width": res.get("width"),
                    "height": res.get("height"),
                    "mode": payload["extra"].get("mode"),
                    "seed": int(plan.get("seed", 0)),
                    "steps": len(plan.get("sigmas") or TURBO_SIGMAS) - 1,
                    "lora": plan.get("lora"),
                    "loraLoadedIn": round(load_sec, 2),
                    "modelLoadSec": round(HOLDER.load_sec, 2),
                    "teSec": round(payload.get("timing", {}).get("te", 0.0), 2),
                    "preprocessSec": round(payload.get("timing", {}).get("preprocess", 0.0), 2),
                    "samplingSec": res.get("samplingSec"),
                    "decodeSec": res.get("decodeSec"),
                    "stepTimes": res.get("stepTimes"),
                    "tiledVae": res.get("tiledVae", False),
                    "totalSec": round(elapsed, 2),
                    "warmed": sorted([f"{a}x{b}" for (a, b) in WARMED]),
                }
                finish_task(task_id, "done", meta=meta, filename=meta["filename"])
            CURRENT["stage"] = "idle"
            CURRENT["task_id"] = None
            if task.get("_q"):
                PENDING.task_done()
        # release per-job cached NPU blocks (inpaint/ref jobs allocate several GB peak)
        try:
            gc.collect()
            torch.npu.empty_cache()
        except Exception:
            pass

    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        pass


# ---- HTTP server (rank0 only) -------------------------------------------------
def daemon_status():
    with TASKS_LOCK:
        cur = dict(CURRENT)
        queued = sum(1 for t in TASKS.values() if t.get("status") == "queued")
        running = sum(1 for t in TASKS.values() if t.get("status") == "running")
    with STATE_LOCK:
        warmed = sorted([f"{a}x{b}" for (a, b) in WARMED])
        warm_pending = [f"{a}x{b}" for (a, b) in WARM_PENDING]
    device_info = {}
    try:
        free, total = torch.npu.mem_get_info()
        device_info = {"vram_free": int(free), "vram_total": int(total)}
    except Exception:
        pass
    return {
        "ok": True,
        "pid": os.getpid(),
        "port": PORT,
        "busy": CURRENT["stage"] != "idle",
        "stage": CURRENT["stage"],
        "currentTask": cur.get("task_id"),
        "queued": queued,
        "running": running,
        "lora": HOLDER.key[0] if HOLDER.key else None,
        "loraStrength": HOLDER.key[1] if HOLDER.key else None,
        "modelLoadSec": round(HOLDER.load_sec, 2),
        "warmed": warmed,
        "warmPending": warm_pending,
        "teResident": CLIP is not None,
        "vaeResident": VAE is not None,
        **device_info,
    }


def parse_multipart(ctype, raw):
    """Minimal multipart/form-data parser (stdlib only, no cgi module)."""
    marker = "boundary="
    i = (ctype or "").find(marker)
    if i < 0:
        raise ValueError("no boundary")
    boundary = ctype[i + len(marker):].split(";")[0].strip().strip('"')
    sep = ("--" + boundary).encode("latin-1")
    fields, files = {}, {}
    for part in raw.split(sep)[1:]:
        if part.startswith(b"--"):
            break
        part = part.lstrip(b"\r\n")
        if b"\r\n\r\n" not in part:
            continue
        head, body = part.split(b"\r\n\r\n", 1)
        if body.endswith(b"\r\n"):
            body = body[:-2]
        disp = ""
        for line in head.decode("latin-1").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line
                break
        if not disp:
            continue
        name = ""
        filename = None
        for seg in disp.split(";")[1:]:
            seg = seg.strip()
            if seg.startswith("name="):
                name = seg[5:].strip('"')
            elif seg.startswith("filename="):
                filename = seg[9:].strip('"')
        if filename is not None:
            files[name] = (filename, body)
        else:
            fields[name] = body.decode("utf-8", "replace")
    return fields, files


ALLOWED_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")


def save_uploaded_image(filename, body, subfolder="", overwrite=False):
    """Save into ComfyUI input dir mimicking ComfyUI /upload/image naming rules."""
    base_name = os.path.basename(str(filename).replace("\\", "/")) or "upload.png"
    stem, ext = os.path.splitext(base_name)
    if ext.lower() not in ALLOWED_IMAGE_EXT:
        raise ValueError("unsupported image type: " + ext)
    sub = "/".join(s for s in str(subfolder or "").replace("\\", "/").split("/")
                   if s and s not in (".", ".."))
    in_base = os.path.realpath(INPUT_DIR)
    target_dir = os.path.realpath(os.path.join(in_base, sub))
    if not (target_dir == in_base or target_dir.startswith(in_base + os.sep)):
        raise ValueError("invalid subfolder")
    os.makedirs(target_dir, exist_ok=True)
    out_name = stem + ext
    n = 1
    while os.path.exists(os.path.join(target_dir, out_name)):
        if overwrite:
            break
        out_name = f"{stem} ({n}){ext}"
        n += 1
    with open(os.path.join(target_dir, out_name), "wb") as f:
        f.write(body)
    return out_name, sub


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        q = parse_qs(u.query)
        try:
            if p in ("/health", "/tp2/status"):
                return self._send_json(200, daemon_status())
            if p == "/system_stats":
                st = daemon_status()
                return self._send_json(200, {
                    "system": {"os": "linux", "comfyui_version": "tp2-daemon"},
                    "devices": [{"name": "Ascend910B TP2", "type": "npu", "index": 0,
                                 "vram_total": st.get("vram_total", 0), "vram_free": st.get("vram_free", 0)}],
                })
            if p.startswith("/tp2/result/"):
                tid = unquote(p[len("/tp2/result/"):])
                with TASKS_LOCK:
                    t = dict(TASKS[tid]) if tid in TASKS else None
                if t is None:
                    return self._send_json(404, {"error": "unknown task", "task_id": tid})
                t.pop("_q", None)
                return self._send_json(200, {"task_id": tid, **t})
            if p == "/view":
                fn = (q.get("filename") or [""])[0]
                sub = (q.get("subfolder") or [""])[0]
                typ = (q.get("type") or ["output"])[0]
                if typ not in ("output", "input"):
                    return self._send_json(400, {"error": "invalid type"})
                if not fn or fn != os.path.basename(fn) or ".." in fn or ".." in sub:
                    return self._send_json(400, {"error": "invalid filename"})
                base = os.path.realpath(OUTPUT_DIR if typ == "output" else INPUT_DIR)
                target = os.path.realpath(os.path.join(base, sub, fn))
                if not target.startswith(base + os.sep) or not os.path.isfile(target):
                    return self._send_json(404, {"error": "not found"})
                with open(target, "rb") as f:
                    data = f.read()
                ext = os.path.splitext(fn)[1].lower()
                ctype = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                         ".webp": "image/webp", ".bmp": "image/bmp", ".gif": "image/gif"}.get(ext, "application/octet-stream")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except Exception:
                    pass
                return
            if p.startswith("/history/"):
                return self._send_json(200, {})
            if p == "/object_info":
                return self._send_json(200, {})
            return self._send_json(404, {"error": "not found"})
        except Exception as e:
            return self._send_json(500, {"error": f"{e!r}"})

    def do_POST(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/upload/image":
            # ComfyUI-compatible image upload (multipart/form-data, field "image")
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                fields, files = parse_multipart(self.headers.get("Content-Type", ""), raw)
                item = files.get("image")
                if item is None:
                    return self._send_json(400, {"error": "missing image field"})
                overwrite = str(fields.get("overwrite", "")).lower() in ("1", "true", "yes")
                name, sub = save_uploaded_image(item[0], item[1], fields.get("subfolder", ""), overwrite)
                return self._send_json(200, {"name": name, "subfolder": sub, "type": "input"})
            except Exception as e:
                return self._send_json(400, {"error": f"upload failed: {e}"})
        body = self._read_json()
        if body is None:
            return self._send_json(400, {"error": "invalid json"})
        try:
            if p == "/tp2/generate":
                plan = body.get("plan")
                if not isinstance(plan, dict):
                    return self._send_json(400, {"error": "missing plan"})
                task_id = str(body.get("task_id") or uuid.uuid4().hex)
                with TASKS_LOCK:
                    if task_id in TASKS:
                        # 幂等：web 重启/重试会带同一 task_id 再提交；直接返回该任务现状，
                        # 由 scheduler 继续轮询 /tp2/result，避免 409 死循环或重复生成。
                        return self._send_json(200, {
                            "task_id": task_id, "duplicate": True,
                            "status": TASKS[task_id].get("status", "queued")})
                    TASKS[task_id] = {"task_id": task_id, "status": "queued",
                                      "createdAt": time.time(), "plan_mode": plan.get("mode")}
                    # prune old tasks
                    if len(TASKS) > 400:
                        old = sorted(TASKS.items(), key=lambda kv: kv[1].get("createdAt", 0))[:100]
                        for k, v in old:
                            if v.get("status") in ("done", "error"):
                                TASKS.pop(k, None)
                PENDING.put({"task_id": task_id, "plan": plan, "_q": True})
                return self._send_json(200, {"task_id": task_id})
            if p == "/tp2/warm":
                sizes = body.get("sizes")
                if sizes:
                    parsed = []
                    for s in sizes:
                        try:
                            ww, hh = s.lower().split("x")
                            parsed.append((int(ww), int(hh)))
                        except Exception:
                            pass
                    enqueue_warm_sizes(parsed or None)
                else:
                    enqueue_warm_sizes()
                return self._send_json(200, {"ok": True, "status": daemon_status()})
            if p == "/tp2/shutdown":
                PENDING.put({"shutdown": True})
                return self._send_json(200, {"ok": True})
            if p == "/prompt":
                return self._send_json(501, {"error": "use /tp2/generate"})
            return self._send_json(404, {"error": "not found"})
        except Exception as e:
            return self._send_json(500, {"error": f"{e!r}"})


def start_http():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, name="tp2-http", daemon=True)
    th.start()
    log(f"HTTP listening on 127.0.0.1:{PORT}")
    return srv


def main():
    log(f"starting TP2 daemon world={WORLD} dev={DEV} port={PORT}")
    warm_env = os.environ.get("TP2_WARM", "1")
    warm_sizes_env = os.environ.get("TP2_WARM_SIZES", "").strip()
    if RANK == 0:
        if warm_sizes_env:
            parsed = []
            for part in warm_sizes_env.split(","):
                part = part.strip()
                if not part:
                    continue
                try:
                    ww, hh = part.lower().split("x")
                    parsed.append((int(ww), int(hh)))
                except Exception:
                    pass
            if parsed:
                enqueue_warm_sizes(parsed)
        elif warm_env != "0":
            enqueue_warm_sizes(ALL_WARM_SIZES)
        start_http()
    try:
        worker_loop()
    except KeyboardInterrupt:
        log("interrupted")
    finally:
        if RANK == 0:
            try:
                os._exit(0)
            except Exception:
                pass


if __name__ == "__main__":
    main()
