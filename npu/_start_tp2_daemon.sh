#!/bin/bash
# 常驻双卡 TP=2 直连生图 daemon（绕过 ComfyUI 服务/执行器）
# rank0 -> NPU2 (logical 0): TE + VAE + DiT一半
# rank1 -> NPU5 (logical 1): DiT一半
set -eo pipefail

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/Ascend/cann-9.1.0/opp/vendors/customize/bin/set_env.bash

export ASCEND_MAX_OP_CACHE_SIZE=4096
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="/data/cxh/ComfyUI:/data/cxh/test:${PYTHONPATH:-}"
export QWEN_PROMPT_PAD_LEN=896
export QWEN_DIT_NORM_LEN=96
export QWEN_SKIP_VISION_TOKENS=1
export SDPA_FIXED_BLOCK=128
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# [FIXED-SHAPE 2026-12-27] 带参考图/重绘的 TE 也定长 padding + DiT 条件定长分桶：
# 消除「换一句 prompt 就重编译数百个 CANN 算子」的根因（实测换 prompt 新增编译 0 个）。
export QWEN_TE_FIXED_SHAPE="${QWEN_TE_FIXED_SHAPE:-1}"
# 持久化算子编译缓存：命中时单算子编译 ~0.2s，未命中 1~17s。缓存目录随部署保留，
# 首次全量预热见 /data/cxh/test/_warm_cache.py；更换新形状前请重跑预热。
export ACL_OP_COMPILER_CACHE_MODE="${ACL_OP_COMPILER_CACHE_MODE:-enable}"
export ACL_OP_COMPILER_CACHE_DIR="${ACL_OP_COMPILER_CACHE_DIR:-/data/cxh/npu_op_cache}"
mkdir -p "$ACL_OP_COMPILER_CACHE_DIR"
export TP2_PORT="${TP2_PORT:-8192}"
# [JIT-FIX 2026-12-27] TP2_JIT_COMPILE=0 时 torch.npu.set_compile_mode(jit_compile=False)，
# 算子直接使用 CANN 内置二进制，彻底跳过 GE 单算子 JIT 编译（无需持久缓存、无需预热）。
# 默认 1 = 保持历史行为；验证通过后再翻转为 0。二者互斥：jit=0 时缓存/预热不再起作用。
export TP2_JIT_COMPILE="${TP2_JIT_COMPILE:-1}"
# 启动后台预热只做 1024² 基础形状（把全部已缓存算子载入进程内存），大尺寸按需 POST /tp2/warm
export TP2_WARM="${TP2_WARM:-1}"
export TP2_WARM_SIZES="${TP2_WARM_SIZES:-1024x1024}"

cd /data/cxh/test
exec /data/cxh/venv_comfy/bin/torchrun --nproc_per_node=2 --master_port="${TP2_MASTER_PORT:-29520}" --standalone _tp2_daemon.py
