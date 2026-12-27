// 工作流加载与参数注入
import fs from 'node:fs';
import { config } from './config.js';
import { resolveStyle } from './styles.js';

const IMAGE_SLOTS = ['image_1', 'image_2', 'image_3', 'image_4', 'image_5'];
const MIN_SIZE = 256;
const MAX_SIZE = 4096;

function roundTo16(v) {
  const n = Math.round(Number(v) / 16) * 16;
  return Number.isFinite(n) ? n : 0;
}

/**
 * 读取工作流 API JSON（ComfyUI Export (API) 格式）。
 * 结构：{ "<node_id>": { "class_type": "...", "inputs": {...} }, ... }
 */
export function loadWorkflow() {
  const raw = fs.readFileSync(config.workflowPath, 'utf-8');
  return JSON.parse(raw);
}

/**
 * 把前端参数注入工作流。
 * @param {object} workflow  工作流对象（会被就地修改）
 * @param {object} params    { text, negative_prompt, steps, cfg, seed, resolution, width, height, image_1..image_N, strength }
 */
export function injectWorkflow(workflow, params) {
  for (const key of Object.keys(workflow)) {
    if (key.startsWith('_')) delete workflow[key];
  }

  let maxId = 0;
  for (const key of Object.keys(workflow)) {
    const n = Number(key);
    if (Number.isFinite(n) && n > maxId) maxId = n;
  }

  // 清理模板里遗留的参考图节点/字段（图片输入按每次请求重新生成）
  let textNode = null;
  let textNodeId = null;
  let samplerNode = null;
  let loraNode = null;
  let loraNodeId = null;
  for (const [nodeId, node] of Object.entries(workflow)) {
    if (!node || typeof node !== 'object') continue;
    if (node.class_type === 'LoadImage') {
      delete workflow[nodeId];
      continue;
    }
    const inputs = node.inputs || (node.inputs = {});

    if (node.class_type === 'KSampler' || node.class_type === 'KSamplerAdvanced') {
      samplerNode = node;
      if (params.steps !== undefined && params.steps !== null) inputs.steps = Number(params.steps);
      if (params.cfg !== undefined && params.cfg !== null) inputs.cfg = Number(params.cfg);
      if (params.seed !== undefined && params.seed !== null) inputs.seed = Number(params.seed);
    } else if (node.class_type === 'TextEncodeQwenImage21' || node.class_type === 'TextEncodeQwenImage') {
      textNode = node;
      textNodeId = nodeId;
      // 只清理文本节点上的旧参考图字段（不要动 SaveImage 等节点的 images 输入）
      delete inputs.images;
      for (const k of Object.keys(inputs)) {
        if (k.startsWith('images.')) delete inputs[k];
      }
      if (params.text !== undefined && params.text !== null) inputs.prompt = String(params.text);
      if (params.negative_prompt !== undefined && params.negative_prompt !== null) {
        inputs.negative_prompt = String(params.negative_prompt);
      }
      if (params.resolution !== undefined && params.resolution !== null && params.resolution !== '') {
        const r = Math.round(Number(params.resolution));
        if (Number.isFinite(r) && r >= 0 && r <= MAX_SIZE) {
          inputs.resolution = Math.round(r / 32) * 32;
        }
      }
    } else if (node.class_type === 'LoraLoaderModelOnly' || node.class_type === 'LoraLoader') {
      loraNode = node;
      loraNodeId = nodeId;
      if (params.strength !== undefined && params.strength !== null) {
        inputs.strength_model = Number(params.strength);
        if (inputs.strength !== undefined) inputs.strength = Number(params.strength);
      }
    }
  }

  // 风格 LoRA：按前端选择或提示词关键词挑一个，写入 lora_name 并补上触发词。
  // 不启用风格时，把 LoRA 节点从图里摘掉、下游直连上游 model，避免加载任何 LoRA 文件。
  const style = resolveStyle(params.text, params.style);
  if (loraNode) {
    if (style) {
      loraNode.inputs.lora_name = style.file;
      loraNode.inputs.strength_model =
        params.strength !== undefined && params.strength !== null ? Number(params.strength) : style.strength;
    } else {
      const upstream = loraNode.inputs.model;
      for (const [id, n] of Object.entries(workflow)) {
        if (id === loraNodeId || !n?.inputs) continue;
        for (const [k, v] of Object.entries(n.inputs)) {
          if (Array.isArray(v) && v[0] === loraNodeId) n.inputs[k] = upstream;
        }
      }
      delete workflow[loraNodeId];
    }
  }
  if (textNode && style?.trigger) {
    const base = String(params.text ?? textNode.inputs.prompt ?? '');
    if (!base.toLowerCase().includes(style.trigger.toLowerCase())) {
      textNode.inputs.prompt = `${style.trigger}, ${base}`;
    }
  }

  // 中文字形增强：Qwen 底模本身支持中文排版，但模板旧的 negative_prompt 含「文字」
  // 会主动抑制字形；量化模型 + LoRA 下小字/多行文字尤其容易糊或漏笔画。
  // 当提示词用引号明确写出文字内容时，追加一段清晰度正向引导（不改动用户原文）。
  if (textNode) {
    const base = String(textNode.inputs.prompt ?? '');
    const quoted = base.match(/["“”「」『']([^"“”「」『']{1,24})["“”「」『']/g) || [];
    if (/[\u4e00-\u9fa5]/.test(quoted.join('')) && !base.includes('笔画正确')) {
      textNode.inputs.prompt = `${base}，文字清晰锐利、笔画正确、字形工整`;
    }
  }

  // 参考图：使用 ComfyUI autogrow 的扁平键格式 images.image_N（不要嵌套 dict！）
  // 嵌套 dict 会导致节点拿不到图像尺寸，输出退化成 resolution×resolution 的方图。
  for (const slot of IMAGE_SLOTS) {
    const filename = params[slot];
    if (!filename) continue;
    const id = String(++maxId);
    workflow[id] = {
      class_type: 'LoadImage',
      inputs: { image: String(filename) },
    };
    if (textNode) {
      textNode.inputs[`images.${slot}`] = [id, 0];
    }
  }

  // 编辑类风格（图像修复 / 图转 3D·CG·粘土 / 融入场景）带参考图时必须走 img2img。
  // 普通 txt2img 里参考图只作为 vision 条件，KSampler 从空 latent 起噪，模型会把参考图
  // 连同水印一起照抄，风格 LoRA 几乎没有改动空间（实测 CG 渲染输出 ≈ 参考图）。
  // 改为：LoadImage → VAEEncode → KSampler.latent_image，并移除 vision 条件，
  // 让 LoRA 在参考图 latent 上按 denoise 重绘；参考图缩放到用户所选尺寸，
  // 跳过 LatentUpscale（尺寸已在 ImageScale 阶段确定）。
  // 风格化生成类（国漫 / 海报 / 国风等）不受影响，仍走 txt2img + vision 条件。
  const editStyle = style?.edit ? style : null;
  const editImage = editStyle ? params.image_1 : null;
  let editActive = false;
  if (editStyle && editImage && samplerNode) {
    // 找到刚注入的 image_1 的 LoadImage 节点 id（inputs.image === editImage）
    let loadId = null;
    for (const [nodeId, node] of Object.entries(workflow)) {
      if (node?.class_type === 'LoadImage' && node.inputs?.image === editImage) { loadId = nodeId; break; }
    }
    // 找到 VAE 节点（优先用文本节点引用的 vae）
    const vaeRef = textNode?.inputs?.vae || ['10', 0];
    if (loadId) {
      // 尺寸由用户自主选择（不被参考图强制决定）：把参考图按所选尺寸缩放后再编码。
      // 关键：参考图任意尺寸（如 700x700 → latent 87x87 非 16 倍数）会触发 JIT 冷编译，
      // 缩放到标准尺寸可命中已预热缓存，编辑类风格不再每次卡十几分钟。
      // crop=center 保持长宽比不拉伸；若要严格保持原构图，用户选对应比例的尺寸即可。
      const ew = Math.max(MIN_SIZE, Math.min(MAX_SIZE, Math.round(Number(params.width || params.height || 1024) / 16) * 16));
      const eh = Math.max(MIN_SIZE, Math.min(MAX_SIZE, Math.round(Number(params.height || params.width || 1024) / 16) * 16));
      const scaleId = String(++maxId);
      workflow[scaleId] = {
        class_type: 'ImageScale',
        inputs: { image: [loadId, 0], upscale_method: 'lanczos', width: ew, height: eh, crop: 'center' },
      };
      const encId = String(++maxId);
      workflow[encId] = {
        class_type: 'VAEEncode',
        inputs: { pixels: [scaleId, 0], vae: vaeRef },
      };
      samplerNode.inputs.latent_image = [encId, 0];
      // denoise 取自风格配置，可由 params.denoise 覆盖（越小越贴近原图，越大风格越明显）
      const dn = Number(params.denoise);
      samplerNode.inputs.denoise = Number.isFinite(dn) && dn > 0 && dn <= 1
        ? dn : (Number(editStyle.denoise) || 0.5);
      // 移除全部参考图 vision 条件，避免「条件 + latent」双重约束把结果钉死在原图
      for (const slot of IMAGE_SLOTS) delete textNode?.inputs[`images.${slot}`];
      editActive = true;
    }
  }

  // 局部重绘：原图 + 遮罩 → VAEEncodeForInpaint，作为采样的初始 latent。
  // noise_mask=true 后，只有涂白的区域会被重新生成，其余像素保持原图。
  // 输出尺寸跟随原图，因此跳过下方的 LatentUpscale。
  const inpaint = params.inpaint_image && params.inpaint_mask;
  if (inpaint && samplerNode && textNode) {
    const imgId = String(++maxId);
    const maskLoadId = String(++maxId);
    const maskId = String(++maxId);
    const encId = String(++maxId);
    const noiseId = String(++maxId);
    workflow[imgId] = { class_type: 'LoadImage', inputs: { image: String(params.inpaint_image) } };
    workflow[maskLoadId] = { class_type: 'LoadImage', inputs: { image: String(params.inpaint_mask) } };
    // 遮罩是黑白图：用红色通道转成 mask（白 = 需要重绘）
    workflow[maskId] = { class_type: 'ImageToMask', inputs: { image: [maskLoadId, 0], channel: 'red' } };
    const grow = Number(params.inpaint_grow);
    workflow[encId] = {
      class_type: 'VAEEncodeForInpaint',
      inputs: { pixels: [imgId, 0], vae: textNode.inputs.vae, mask: [maskId, 0], grow_mask_by: Number.isFinite(grow) ? grow : 6 },
    };
    // 本版 ComfyUI 的 VAEEncodeForInpaint 不带 noise_mask 入参，噪声遮罩用单独节点设置
    workflow[noiseId] = { class_type: 'SetLatentNoiseMask', inputs: { samples: [encId, 0], mask: [maskId, 0] } };
    samplerNode.inputs.latent_image = [noiseId, 0];
    if (params.cfg === undefined || params.cfg === null) samplerNode.inputs.cfg = 1;
    return workflow;
  }

  // 输出尺寸：用 LatentUpscale 精确指定像素宽高。
  // Qwen 2.1 的 latent 下采样 16；LatentUpscale 内部按 width//8 取 latent 尺寸，
  // 所以这里传入 target/2（例如 1280×720 → width=640, height=360 → latent 80×45）。
  // 文本编码节点输出的是全零空 latent，缩放不会引入任何噪声/画质变化。
  let targetW = 0;
  let targetH = 0;
  const skipUpscale = editActive; // 编辑类 img2img 尺寸跟随参考图
  if (!skipUpscale && samplerNode && params.width !== undefined && params.width !== null && params.width !== '' &&
      params.height !== undefined && params.height !== null && params.height !== '') {
    targetW = roundTo16(params.width);
    targetH = roundTo16(params.height);
    if (targetW >= MIN_SIZE && targetH >= MIN_SIZE && targetW <= MAX_SIZE && targetH <= MAX_SIZE) {
      const source = Array.isArray(samplerNode.inputs.latent_image)
        ? samplerNode.inputs.latent_image
        : (textNodeId ? [textNodeId, 2] : null);
      if (source) {
        const upId = String(++maxId);
        workflow[upId] = {
          class_type: 'LatentUpscale',
          inputs: {
            samples: source,
            upscale_method: 'nearest-exact',
            width: Math.round(targetW / 2),
            height: Math.round(targetH / 2),
            crop: 'disabled',
          },
        };
        samplerNode.inputs.latent_image = [upId, 0];
      }
    }
  }

  // 竖版大图 VAE decode 优化（形状复用，零新增编译、画质无损）：
  // Qwen 2.1 的 VAE 编译缓存按 latent 形状 [C,H,W] 区分。横版 3840×2160 的
  // latent 为 [1,64,135,240]，已预热缓存、decode 仅 ~6s；竖版 2160×3840 的
  // latent 为 [1,64,240,135]（H/W 互换），是全新形状，会触发整套 VAE 算子
  // 重新 JIT 编译（4.8 万 kernel、>60min 才能出图）。
  // 解法：decode 前把竖版 latent 旋转 90° 变成横版形状 → 命中横版缓存 →
  //       decode 出横版图 → 再把图旋转 270° 还原成竖版。纯空间旋转无插值，
  //       像素完全一致；实测竖版 decode 从 >60min 降到 6.1s。
  // 仅对竖版大图（H>W 且 H>=2048）启用；横版与常规尺寸完全不动。
  const isTall = targetH > targetW && targetH >= 2048;
  if (isTall && samplerNode) {
    let decodeNode = null;
    let decodeId = null;
    for (const [nodeId, node] of Object.entries(workflow)) {
      if (node?.class_type === 'VAEDecode') { decodeNode = node; decodeId = nodeId; break; }
    }
    if (decodeNode) {
      const originalSamples = decodeNode.inputs.samples; // 原接 KSampler [samplerId,0]
      // 1) latent 旋转 90°：[1,64,240,135] -> [1,64,135,240]（横版缓存形状）
      const latentRotId = String(++maxId);
      workflow[latentRotId] = {
        class_type: 'LatentRotate',
        inputs: { samples: originalSamples, rotation: '90 degrees' },
      };
      decodeNode.inputs.samples = [latentRotId, 0];
      // 2) decode 出横版图后旋转 270° 还原成竖版
      const imageRotId = String(++maxId);
      workflow[imageRotId] = {
        class_type: 'ImageRotate',
        inputs: { image: [decodeId, 0], rotation: '270 degrees' },
      };
      // 3) 把所有消费 VAEDecode 输出的 SaveImage 改接旋转后的图
      for (const node of Object.values(workflow)) {
        if (node?.class_type === 'SaveImage' &&
            Array.isArray(node.inputs?.images) && node.inputs.images[0] === decodeId) {
          node.inputs.images = [imageRotId, 0];
        }
      }
    }
  }

  return workflow;
}

/**
 * 构建提交给 ComfyUI /prompt 的请求体。
 */
export function buildPromptPayload(params) {
  const workflow = loadWorkflow();
  const p = { ...params };
  if (p.seed === undefined || p.seed === null) {
    p.seed = Math.floor(Math.random() * 1e15);
  }
  injectWorkflow(workflow, p);
  return { prompt: workflow };
}
