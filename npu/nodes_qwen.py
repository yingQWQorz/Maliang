import node_helpers
import comfy.utils
import math
from typing_extensions import override
from comfy_api.latest import ComfyExtension, io
import comfy.model_management
import torch
import nodes

# [PAD-NORM 2026-12-23] Normalize DiT text-token length to a fixed L_NORM.
# TE still pads to QWEN_PROMPT_PAD_LEN (896 -> 882) so the text encoder hits
# CANN static-shape JIT cache. Here we crop TE pad by attention_mask (real
# tokens only), then repeat the real token span up to QWEN_DIT_NORM_LEN
# (default 128). This is exactly how ComfyUI's native CONDCrossAttn.concat
# aligns unequal pos/neg conditioning ("padding with repeat doesn't change
# result"), so no new mask / no extra attention kernel / no extra VRAM:
# DiT shape is constant -> static JIT cache hits across any prompt length.
# Conditioning item format: [embed_tensor(B,S,D), {"pooled_output":.., "attention_mask":..}]
def _crop_te_pad(cond):
    try:
        if not isinstance(cond, (list, tuple)):
            return cond, None
        out, real_lens = [], []
        for item in cond:
            if not isinstance(item, (list, tuple)) or len(item) == 0:
                out.append(item); continue
            emb = item[0]
            dct, dct_idx = None, None
            for _i in range(1, len(item)):
                if isinstance(item[_i], dict) and "attention_mask" in item[_i]:
                    dct = dict(item[_i]); dct_idx = _i; break
            if dct is None or not hasattr(emb, "shape") or len(emb.shape) != 3:
                out.append(item); continue
            am = dct["attention_mask"]
            if torch.is_tensor(am):
                if am.ndim == 1:
                    am = am.unsqueeze(0)
                valid = (am[0] != 0).nonzero(as_tuple=True)[0]
                if valid.numel() > 0:
                    start_i, end_i = int(valid[0].item()), int(valid[-1].item()) + 1
                    emb = emb[:, start_i:end_i]
                    am = am[:, start_i:end_i]
                    real_lens.append(int(emb.shape[1]))
                    dct["attention_mask"] = am
            new_item = [emb] + [dict(item[i]) if isinstance(item[i], dict) else item[i] for i in range(1, len(item))]
            if dct_idx is not None:
                new_item[dct_idx] = dct
            out.append(new_item)
        return out, (max(real_lens) if real_lens else None)
    except Exception as _e:
        print("[PAD-NORM] crop disabled due to error:", _e, flush=True)
        return cond, None


def _normalize_conditioning_pair(positive, negative, pos_real, neg_real, norm_len):
    if pos_real is None or neg_real is None:
        return positive, negative
    try:
        L = max(norm_len, pos_real, neg_real)
        for tag, cond in (("pos", positive), ("neg", negative)):
            new_c = []
            for item in cond:
                emb = item[0]
                dct, dct_idx = None, None
                for _i in range(1, len(item)):
                    if isinstance(item[_i], dict) and "attention_mask" in item[_i]:
                        dct = dict(item[_i]); dct_idx = _i; break
                am = dct["attention_mask"] if dct is not None and torch.is_tensor(dct["attention_mask"]) else None
                cur = emb.shape[1]
                if cur != L and cur > 0:
                    r = (L + cur - 1) // cur
                    emb = emb.repeat(1, r, 1)[:, :L]
                    if am is not None:
                        am = am.repeat(1, r)[:, :L]
                if dct is not None and am is not None:
                    dct["attention_mask"] = am
                new_item = [emb] + [dict(item[i]) if isinstance(item[i], dict) else item[i] for i in range(1, len(item))]
                if dct_idx is not None:
                    new_item[dct_idx] = dct
                new_c.append(new_item)
            cond[:] = new_c
        print(f"[PAD-NORM] real pos={pos_real} neg={neg_real} -> repeat to DiT L={L}", flush=True)
        return positive, negative
    except Exception as _e:
        print("[PAD-NORM] normalize disabled due to error:", _e, flush=True)
        return positive, negative


class TextEncodeQwenImageEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeQwenImageEdit",
            display_name="Text Encode Qwen Image Edit",
            category="model/conditioning/qwen image",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Image.Input("image", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, vae=None, image=None) -> io.NodeOutput:
        ref_latent = None
        if image is None:
            images = []
        else:
            samples = image.movedim(-1, 1)
            total = int(1024 * 1024)

            scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
            width = round(samples.shape[3] * scale_by)
            height = round(samples.shape[2] * scale_by)

            s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
            image = s.movedim(1, -1)
            images = [image[:, :, :, :3]]
            if vae is not None:
                ref_latent = vae.encode(image[:, :, :, :3])

        tokens = clip.tokenize(prompt, images=images)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if ref_latent is not None:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [ref_latent]}, append=True)
        return io.NodeOutput(conditioning)


class TextEncodeQwenImageEditPlus(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeQwenImageEditPlus",
            display_name="Text Encode Qwen Image Edit Plus",
            category="model/conditioning/qwen image",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Image.Input("image1", optional=True),
                io.Image.Input("image2", optional=True),
                io.Image.Input("image3", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, vae=None, image1=None, image2=None, image3=None) -> io.NodeOutput:
        ref_latents = []
        images = [image1, image2, image3]
        images_vl = []
        llama_template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        image_prompt = ""

        for i, image in enumerate(images):
            if image is not None:
                samples = image.movedim(-1, 1)
                total = int(384 * 384)

                scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
                width = round(samples.shape[3] * scale_by)
                height = round(samples.shape[2] * scale_by)

                s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
                images_vl.append(s.movedim(1, -1))
                if vae is not None:
                    total = int(1024 * 1024)
                    scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
                    width = round(samples.shape[3] * scale_by / 8.0) * 8
                    height = round(samples.shape[2] * scale_by / 8.0) * 8

                    s = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
                    ref_latents.append(vae.encode(s.movedim(1, -1)[:, :, :, :3]))

                image_prompt += "Picture {}: <|vision_start|><|image_pad|><|vision_end|>".format(i + 1)

        tokens = clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=llama_template)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if len(ref_latents) > 0:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)
        return io.NodeOutput(conditioning)


class TextEncodeQwenImage21(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeQwenImage21",
            display_name="Text Encode Qwen Image 2.1",
            category="model/conditioning/qwen image",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.String.Input("negative_prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Int.Input("resolution", default=1024, min=0, max=4096, step=32,
                             tooltip="Reference images are resized to about resolution x resolution pixels, at multiples of 32, preserving aspect ratio. 0 keeps each reference at its own size, rounded to a multiple of 32. "),
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, 17)],
                        min=0,
                    ),
                    tooltip="Reference images, seen by the text encoder and spliced into the sequence as VAE latents.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent",
                                 tooltip="Empty latent on the first reference image's size, to match with sampling as any other size shifts the edit."),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, negative_prompt, vae=None, resolution=1024, images: io.Autogrow.Type = None) -> io.NodeOutput:
        # [PROMPT-NORM] Strip leading/trailing whitespace from prompts so the
        # same visible text always yields the same token count (and thus the
        # same attention shape). Without this, a trailing newline from a UI
        # text box adds +1 token and forces a full CANN JIT recompile of all
        # attention ops even though the text looks identical.
        if isinstance(prompt, str):
            prompt = prompt.strip()
        if isinstance(negative_prompt, str):
            negative_prompt = negative_prompt.strip()
        ref_latents = []
        images_vl = []
        images = images or {}
        latent_w = latent_h = resolution or 1024
        for name in sorted(images, key=lambda n: int(n.rsplit("_", 1)[-1])):
            image = images[name]
            if image is None:
                continue
            # same resize for the text encoder and the VAE, so every vision slot covers 2x2 latents; one image per input
            samples = image[:1].movedim(-1, 1)
            if resolution > 0:
                ratio = samples.shape[3] / samples.shape[2]
                width = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
                height = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
            else:
                width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
            width, height = max(32, width), max(32, height)
            if (width, height) == (samples.shape[3], samples.shape[2]):
                s = image[:1]
            else:
                s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            if not images_vl:
                latent_w, latent_h = width, height
            rgb = s[:, :, :, :3]
            if s.shape[-1] > 3:
                rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])  # the vision tower sees alpha over white, the vae keeps all four
            images_vl.append(rgb)
            if vae is not None:
                ref_latents.append(vae.encode(s))

        keep_vision = len(ref_latents) == 0
        # [TOKENPAD-BUCKET] Pad text tokens to a fixed-length bucket so the
        # Qwen text-encoder sequence shape stays constant for reference-image
        # jobs. This lets CANN JIT cache hit instead of recompiling hundreds of
        # kernels whenever the prompt changes by one word or punctuation.
        # QWEN_PROMPT_PAD_LEN=0 disables it. Pad tokens become attention_mask=0
        # automatically, so image quality is unaffected. Only for image jobs.
        import os as _pad_os
        # [FIXED-SHAPE 2026-12-26] QWEN_TE_FIXED_SHAPE=1 extends the pure-text
        # fixed-shape TE padding to reference/inpaint (vision) jobs too. Pad
        # tokens are appended at the END of the token batch (pad_left=False),
        # so image_spans / image_slots / mrope positions are unchanged; the
        # trailing pad span is cropped by attention_mask afterwards. This keeps
        # both the Qwen3-VL text-transformer sequence AND the DiT conditioning
        # length on a small set of fixed buckets, so CANN JIT cache hits instead
        # of recompiling hundreds of kernels for every new prompt length.
        _fixed_shape = _pad_os.environ.get("QWEN_TE_FIXED_SHAPE", "0") == "1"
        _pad_len = 0
        if _fixed_shape or not images_vl:
            try:
                _pad_len = int(_pad_os.environ.get("QWEN_PROMPT_PAD_LEN", "0"))
            except ValueError:
                _pad_len = 0
            if _pad_len < 0:
                _pad_len = 0
        _tok_kw = {"min_length": _pad_len} if _pad_len > 0 else {}
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True, **_tok_kw))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True, **_tok_kw))
        # [PAD-NORM 2026-12-23] crop TE pad then normalize DiT text length to L_NORM
        # by repeating the real token span (ComfyUI native concat rule, no extra mask).
        try:
            _norm_len = int(_pad_os.environ.get("QWEN_DIT_NORM_LEN", "128"))
        except ValueError:
            _norm_len = 128
        if _norm_len < 1:
            _norm_len = 128
        if _pad_len > 0:
            positive, pos_real = _crop_te_pad(positive)
            negative, neg_real = _crop_te_pad(negative)
            # Bucket the DiT conditioning length: never truncate real tokens
            # (long prompts keep their full span), but quantize to a small set
            # of shapes so almost every job hits the same compiled kernels.
            _real = max(pos_real or 0, neg_real or 0, 1)
            _L = max(_norm_len, ((_real + _norm_len - 1) // _norm_len) * _norm_len)
            positive, negative = _normalize_conditioning_pair(positive, negative, pos_real, neg_real, _L)
        if len(ref_latents) > 0:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)
        latent = torch.zeros([1, 64, latent_h // 16, latent_w // 16], device=comfy.model_management.intermediate_device())
        return io.NodeOutput(positive, negative, {"samples": latent})


class QwenImage21Cache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QwenImage21Cache",
            display_name="Qwen Image 2.1 Cache",
            category="model/conditioning/qwen image",
            description=(
                "Allows setting the KV cache device and quantization, by default the model uses the auto -option. Quantization potentially speeds up edit workflows when memory starved "
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("device", options=["auto", "gpu", "cpu", "off"], default="auto",
                               tooltip="auto uses spare VRAM, then RAM. cpu (RAM) is prefetched behind compute and costs little speed. off recomputes the prefix every step, which is slower but is the one way to rule the cache out."),
                io.Combo.Input("dtype", options=["default", "int8", "int4"], default="default",
                               tooltip="Storage precision. default is lossless. int8 halves the cache at about bf16 accuracy, int4 quarters it but roughly doubles the per-step error."),
            ],
            outputs=[io.Model.Output()],
            is_experimental=True,
        )

    @classmethod
    def execute(cls, model, device, dtype) -> io.NodeOutput:
        m = model.clone()
        m.model_options["transformer_options"]["qwen_image21_cache"] = {"device": device, "dtype": dtype}
        return io.NodeOutput(m)


class EmptyQwenImageLayeredLatentImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EmptyQwenImageLayeredLatentImage",
            display_name="Empty Qwen Image Layered Latent",
            category="model/latent/qwen",
            inputs=[
                io.Int.Input("width", default=640, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=640, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("layers", default=3, min=0, max=nodes.MAX_RESOLUTION, step=1),
                io.Int.Input("batch_size", default=1, min=1, max=4096),
            ],
            outputs=[
                io.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, width, height, layers, batch_size=1) -> io.NodeOutput:
        latent = torch.zeros([batch_size, 16, layers + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
        return io.NodeOutput({"samples": latent})


class QwenExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            TextEncodeQwenImageEdit,
            TextEncodeQwenImageEditPlus,
            TextEncodeQwenImage21,
            QwenImage21Cache,
            EmptyQwenImageLayeredLatentImage,
        ]


async def comfy_entrypoint() -> QwenExtension:
    return QwenExtension()
