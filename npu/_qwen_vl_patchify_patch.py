# -*- coding: utf-8 -*-
"""CANN-safe replacement for comfy.text_encoders.qwen_vl.qwen2vl_patchify.

The stock implementation reshapes to a 9-D tensor and calls permute() on it.
Ascend CANN's Transpose op tiling rejects 9 axes ("Invalid axis num 9"), so
any multi-image / non-skipped vision encode path crashes inside TE. This
rewrite produces the exact same flattened patches and grid using only <=7-D
transposes (unfold -> 6-D permute -> 7-D permute).
"""
import torch
import torch.nn.functional as F


def qwen2vl_patchify_safe(pixel_values, patch_size, temporal_patch_size, merge_size):
    # pixel_values: [T, C, H, W]
    T, C, H, W = pixel_values.shape
    grid_t = T // temporal_patch_size
    grid_h = H // patch_size
    grid_w = W // patch_size
    gh = grid_h // merge_size
    gw = grid_w // merge_size
    pp = patch_size * patch_size

    # F.unfold over each (t, c) plane -> [T*C, pp, grid_h*grid_w]
    patches = F.unfold(
        pixel_values.reshape(T * C, 1, H, W),
        kernel_size=patch_size, stride=patch_size)
    # [T*C, pp, gh, m, gw, m] -> permute -> [T*C, gh, gw, m, m, pp]
    u = patches.reshape(grid_t * temporal_patch_size * C, pp, gh, merge_size, gw, merge_size)
    u = u.permute(0, 2, 4, 3, 5, 1)
    # split T*C back to (grid_t, tp, C), merge merge dims
    u = u.reshape(grid_t, temporal_patch_size, C, gh, gw, merge_size * merge_size, pp)
    # [grid_t, gh, gw, m*m, C, tp, pp]  (7-D transpose)
    u = u.permute(0, 3, 4, 5, 2, 1, 6)
    flatten_patches = u.reshape(
        grid_t * grid_h * grid_w,
        C * temporal_patch_size * pp)
    grid = torch.tensor([[grid_t, grid_h, grid_w]], device=pixel_values.device, dtype=torch.long)
    return flatten_patches, grid


def install():
    import comfy.text_encoders.qwen_vl as qwen_vl
    qwen_vl.qwen2vl_patchify = qwen2vl_patchify_safe
    # qwen3vl.py imports the module and calls qwen_vl.process_qwen2vl_images
    # which resolves qwen2vl_patchify at call time from module globals.
    import comfy.text_encoders.qwen3vl  # noqa: F401  ensure module loaded
    print("[qwen_vl_patchify_patch] installed CANN-safe patchify (<=7-D transpose)", flush=True)


def _orig_patchify(pixel_values, patch_size, temporal_patch_size, merge_size):
    grid_t = pixel_values.shape[0] // temporal_patch_size
    channel = pixel_values.shape[1]
    grid_h = pixel_values.shape[2] // patch_size
    grid_w = pixel_values.shape[3] // patch_size
    patches = pixel_values.reshape(
        grid_t, temporal_patch_size, channel, grid_h // merge_size,
        merge_size, patch_size, grid_w // merge_size, merge_size, patch_size)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten_patches = patches.reshape(
        grid_t * grid_h * grid_w,
        channel * temporal_patch_size * patch_size * patch_size)
    return flatten_patches, torch.tensor(
        [[grid_t, grid_h, grid_w]], device=pixel_values.device, dtype=torch.long)


if __name__ == "__main__":
    # CPU self-check against the stock 9-D implementation.
    torch.manual_seed(0)
    for shape in [(2, 3, 64, 64), (2, 3, 128, 96), (4, 3, 64, 64)]:
        x = torch.randn(*shape)
        a, ga = _orig_patchify(x, 16, 2, 2)
        b, gb = qwen2vl_patchify_safe(x, 16, 2, 2)
        assert a.shape == b.shape and torch.equal(a, b) and torch.equal(ga, gb), (a.shape, b.shape)
    print("CPU_EQ_OK")
    if torch.npu.is_available():
        dev = torch.device("npu:0")
        for shape in [(2, 3, 1024, 1024), (2, 3, 64, 64)]:
            x = torch.randn(*shape, device=dev)
            b, gb = qwen2vl_patchify_safe(x, 16, 2, 2)
            torch.npu.synchronize()
            print("NPU_OK", shape, tuple(b.shape), gb.tolist(), flush=True)
