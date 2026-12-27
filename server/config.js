// 惠大马良 - 后端配置
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

export const config = {
  // ComfyUI 内部地址（对调后：ComfyUI 在内部 8189，外部只暴露前端 8188）
  comfyUrl: process.env.COMFY_URL || 'http://127.0.0.1:8189',
  // 本 Web 封装服务端口（对外入口）
  port: Number(process.env.PORT || 8188),
  // 工作流 API JSON 路径（Export (API) 导出）
  workflowPath: process.env.WORKFLOW_PATH || path.join(ROOT, 'workflow', 'qwen-image.api.json'),
  // 静态前端目录（构建产物）
  clientDist: path.join(ROOT, 'client', 'dist'),

  // 工作流注入规则：按 class_type 匹配节点，把前端参数写进 inputs
  // 支持别名数组，兼容不同 ComfyUI 版本的节点类名。
  // 字段名 → 工作流 inputs 的键
  inject: {
    // 采样节点（别名兼容）
    KSampler: {
      classTypes: ['KSampler', 'KSamplerAdvanced'],
      fields: {
        steps: 'steps',
        cfg: 'cfg',
      },
    },
    // 正面提示词节点
    TextEncodeQwenImage21: {
      classTypes: ['TextEncodeQwenImage21', 'TextEncodeQwenImage'],
      fields: {
        text: 'text',
        // 参考图：image_1 / image_2（autogrow 分组，接图到这两个输入）
        image_1: 'image_1',
        image_2: 'image_2',
      },
    },
    // LoRA 强度（别名兼容多种 LoRA 加载节点）
    LoRA: {
      classTypes: ['LoraLoader', 'LoraLoaderModelOnly', 'Load_LoRA', 'LoraLoader'],
      fields: {
        strength: 'strength',
      },
    },
  },
};
