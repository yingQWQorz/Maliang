# 惠大马良 · HuidaMaliang

> 对话式 AI 生图 + 无限画布前端，基于 Qwen-Image 2.1 与 ComfyUI 构建的完整前后端软件。

## 功能

- **对话生图**：自然语言描述直接出图，支持多轮对话与参考图
- **无限画布**：在任意位置放置、拖拽、缩放生成结果，自由编排
- **参考图**：支持多张参考图输入，按固定形状分桶，换 prompt 不重编译
- **局部重绘**：画笔蒙版局部编辑（inpaint）
- **风格 / LoRA**：内置风格预设，LoRA 强度可调
- **分辨率**：从 1024 到 4K（横竖版）多尺寸可选
- **桌面客户端**：Electron 打包的 Windows 版（生图工作台 + 后台监控）

## 架构

```
┌──────────────────────────┐     ┌──────────────────────────┐
│  apps/desktop  (Electron)│     │  apps/monitor  (Electron)│
│  生图工作台 / 后台监控     │     │  后台监控                │
└────────────┬─────────────┘     └────────────┬─────────────┘
             │ HTTP                         │ /api/monitor/state
             ▼                              ▼
┌──────────────────────────────────────────────────────────┐
│  server/  Node 代理 + 调度 (:8188)                        │
│  index.js / workflow.js / styles.js / scheduler.js         │
│  静态资源来自 web/ 的构建产物 client/dist                    │
└──────────────────────────┬───────────────────────────────┘
                           │ ComfyUI API / TP2 daemon
                           ▼
┌──────────────────────────────────────────────────────────┐
│  npu/  昇腾 NPU 推理侧（双卡 TP=2，:8192）                  │
│  _tp2_daemon.py / _start_tp2_daemon.sh / _warm_cache.py    │
└──────────────────────────────────────────────────────────┘
```

## 目录结构

```
├── apps/
│   ├── desktop/        # 桌面客户端「惠大马良-生图工作台」(Electron)
│   └── monitor/        # 后台监控客户端 (Electron)
├── server/             # Web 后端：代理 / 工作流 / 风格 / 调度
├── web/                # Web 前端源码 (Vite + React)
├── workflow/           # ComfyUI 工作流定义 (qwen-image.api.json)
├── npu/                # 昇腾 NPU 推理侧（TP2 daemon / 预热 / 探针）
├── README.md
└── LICENSE
```

## 快速开始

### 后端

```bash
cd server
npm install
node index.js          # 监听 :8188
```

环境变量：`COMFY_URL`（默认 `http://127.0.0.1:8189`）、`PORT`（默认 8188）、`WORKFLOW_PATH`。

### 前端

```bash
cd web
npm install
npm run build          # 产物输出到 client/dist，由 server 托管
npm run dev            # 开发模式
```

### 桌面客户端

```bash
cd apps/desktop
npm install
npm start              # 本地调试
npm run dist           # 打包 exe
```

### NPU 推理侧

```bash
cd npu
bash _start_tp2_daemon.sh    # 启动 TP2 守护进程（双卡 TP=2）
python _warm_cache.py        # 预热算子编译缓存（首次/换模型后）
```

## 环境要求

| 组件 | 说明 |
|---|---|
| NPU | 华为昇腾 910B ×2（CANN 9.1.0） |
| Python | 3.12+ / PyTorch-NPU |
| ComfyUI | 0.47.0 |
| 模型 | Qwen-Image 2.1（DiT 7B + Qwen3-VL 8B + VAE） |
| Node | 22.x |

## 常见问题

**Q: 出图很慢 / 忽快忽慢？**
A: 通常是一次性算子编译（CANN 单算子 JIT）导致。保持 `ACL_OP_COMPILER_CACHE_MODE=enable`，并在部署后执行一次 `npu/_warm_cache.py` 预热；换 prompt 不会触发重编译（TE 已定长分桶）。

**Q: 换 LoRA 后第一步很慢？**
A: 切换 LoRA 时会重建 int8 分片与 NZ 排布缓存，首步约 60s，后续每步 ~1.4s。属已知行为。

**Q: 桌面客户端服务器地址在哪里改？**
A: 托盘菜单 → 软件设置，或修改用户目录下的 `app-config.json` / `monitor-config.json`。

## License

MIT © 2026 yingQWQorz
