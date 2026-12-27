// 风格 LoRA 预设。
// 全部为 Qwen-Image-2.1 / DiffSynth-Studio rank16，张量键名 transformer_blocks.*.lora_A.default.weight，
// 与 ComfyUI 的 LoraLoaderModelOnly 直接兼容。文件放在 ComfyUI/models/loras/。
// 旧的二次元 LoRA（qwen-image2.1-lora-Anime_c1-st8000.safetensors）已不再使用。
export const STYLE_PRESETS = [
  // ---- 流行风格 ----
  {
    key: 'comic', group: '流行风格', label: '国漫漫画', desc: '国漫分镜、动画插画、绘本感',
    file: 'gmcj_c1-st6000.safetensors', trigger: '国漫风格', strength: 0.85,
    keywords: ['漫画', '国漫', '动漫', '条漫', '分镜', '卡通', '动画', '绘本', '线稿'],
  },
  {
    key: 'poster', group: '流行风格', label: '海报设计', desc: '海报主视觉、版式、封面、宣传图',
    file: 'Q2.1_Poster_c1-st8000.safetensors', trigger: '', strength: 0.85,
    keywords: ['海报', '招贴', '宣传图', '封面', '版式', '排版', 'banner', '主视觉', '广告'],
  },
  {
    key: 'culture', group: '流行风格', label: '文创牌卡', desc: '复古插画牌卡、周边、国潮包装',
    file: 'fuguchahua_c1-st8000.safetensors', trigger: '复古插画牌卡设计', strength: 0.85,
    keywords: ['文创', '牌卡', '卡牌', '塔罗', '徽章', '明信片', '冰箱贴', '贴纸', '周边', '复古插画'],
  },
  {
    key: 'infographic', group: '流行风格', label: '国风插画', desc: '国风人物信息图、宋韵、水墨',
    file: 'guofeng-infographic-lora_c1-st6000.safetensors', trigger: 'guofeng', strength: 0.8,
    keywords: ['信息图', '国风', '古风', '宋韵', '工笔', '长图', '国潮插画'],
  },
  // ---- 产品设计 ----
  {
    key: 'render3d', group: '产品设计', label: '3D 渲染', desc: '产品三维效果图、材质光影',
    file: 'Qwen-Image-2.1-3D-lora_c2-st3000.safetensors', trigger: '3D', strength: 0.8, edit: true, denoise: 0.6,
    keywords: ['3d', '三维', 'c4d', 'blender', '渲染', '建模', '立体', '效果图'],
  },
  {
    key: 'cg', group: '产品设计', label: 'CG 渲染', desc: '游戏资产感、次世代材质',
    file: 'qwen-image-2.1-3DCG_c1-st6000.safetensors', trigger: '3DCG', strength: 0.8, edit: true, denoise: 0.62,
    keywords: ['cg', '次世代', '游戏资产', 'pbr', '高模'],
  },
  {
    key: 'clay', group: '产品设计', label: '粘土手办', desc: '潮玩、手办、泥塑质感',
    file: 'Qwen-Image-2.1-Clay-Sculpture-Style-3000.safetensors', trigger: 'clay sculpture style', strength: 0.8, edit: true, denoise: 0.6,
    keywords: ['粘土', '黏土', '手办', '潮玩', '泥塑', '盲盒'],
  },
  {
    key: 'blend', group: '产品设计', label: '产品融入场景', desc: '把物品自然合成进真实场景',
    file: '物体无缝融入场景rh-qwen-image-2.1-lora.safetensors', trigger: 'pengyu', strength: 0.8, edit: true, denoise: 0.55,
    keywords: ['融入', '合成', '摆拍', '场景图', '产品摄影'],
  },
  {
    key: 'font', group: '产品设计', label: '字体设计', desc: '艺术字、字标、标题字形',
    file: 'Qwen2-1-Font.safetensors', trigger: 'font', strength: 0.8,
    keywords: ['字体', '字标', '标题字', '艺术字', '字形', 'logo', '标志设计', '字设计'],
  },
  {
    key: 'shoes', group: '产品设计', label: '鞋履设计', desc: '高跟鞋、运动鞋、鞋类产品',
    file: 'heels-lora-qwen-image-2.1-v1_c1-st6000.safetensors', trigger: '', strength: 0.8,
    keywords: ['鞋', '高跟鞋', '球鞋', '运动鞋', '鞋履'],
  },
  // ---- 美术绘画 ----
  {
    key: 'sketch', group: '美术绘画', label: '手绘水彩', desc: '手绘线条加淡彩，速写本画风',
    file: 'qwen-image2.1-Sketchbook_c1-st8000.safetensors', trigger: '手绘线条水彩', strength: 0.8,
    keywords: ['手绘', '线稿', '速写', ' sketchbook', '淡彩', '插画'],
  },
  {
    key: 'watercolor', group: '美术绘画', label: '水彩', desc: '水彩画质感、通透晕染',
    file: 'XB_QWEN-IMAGE-2-1_SC_c1-st6000.safetensors', trigger: '水彩', strength: 0.8,
    keywords: ['水彩', '水彩画', 'watercolor'],
  },
  {
    key: 'lineart', group: '美术绘画', label: '淡彩白描', desc: '白描线描、淡彩设色',
    file: 'Qwen-image-2.1-xm_c1-st6000.safetensors', trigger: '淡彩白描', strength: 0.8,
    keywords: ['白描', '线描', '淡彩', '线画'],
  },
  {
    key: 'ink', group: '美术绘画', label: '水墨', desc: '粗线条水墨、写意国画',
    file: 'qwen-image2.1-cuxiantiaoshuimo_c1-st6000.safetensors', trigger: '粗线条水墨', strength: 0.8,
    keywords: ['水墨', '国画', '写意', '水墨画'],
  },
  // ---- 摄影 ----
  {
    key: 'film', group: '摄影', label: '胶片摄影', desc: '富士胶片色调、复古照片感',
    file: 'Qwen-Image-2.1-fujifilm-NC_c1-st6000.safetensors', trigger: '', strength: 0.8,
    keywords: ['胶片', '菲林', '富士', '柯达', '胶卷', '复古照片'],
  },
  // ---- 图像修复 ----
  // ausboss/Qwen-Image-2.1-Restore-LoRA（rank 32，ComfyUI key 格式，无触发词）。
  // 用法：把要修复的照片（约 2MP，边长 32 的倍数）作为参考图 image_1，选这个风格；
  // 提示词用下面的 trigger 指令 + 用户补充描述。strength 1.0 = 最贴近原图（柔和但清晰），
  // 模糊照片可降到 0.5；老照片/划痕可用 old-photo 指令（见 docs）。
  {
    key: 'restore', group: '图像修复', label: '超清修复', desc: '去模糊 / 噪点 / 压缩伪影，恢复清晰细节（需参考图，建议约 2MP）',
    file: 'qwen-image-2.1-restore.safetensors',
    trigger: 'Restore the photo: remove blur, noise and compression artifacts and recover sharp, natural detail, keeping the same composition, people and colors.',
    strength: 1.0, edit: true, denoise: 0.5,
    keywords: ['图像修复', '照片修复', '画质修复', '修复老照片', '修复这张照片', '去模糊', '超分辨率', '压缩伪影', '变清晰', 'restore the photo'],
  },
];


/** 供前端使用的风格列表（不暴露文件名与触发词）。 */
export function styleList() {
  return {
    auto: { key: 'auto', label: '自动匹配', desc: '按提示词里的风格关键词挑选 LoRA' },
    none: { key: 'none', label: '不启用 LoRA', desc: '使用底模原始风格' },
    presets: STYLE_PRESETS.map(({ key, group, label, desc }) => ({ key, group, label, desc })),
    groups: [...new Set(STYLE_PRESETS.map((s) => s.group))],
  };
}

/**
 * 决定本次生成用哪个风格。
 * @param {string} text 提示词
 * @param {string} key  前端风格 key：auto / none / 预设 key
 * @returns {object|null} 预设对象，null 表示不加载 LoRA
 */
export function resolveStyle(text = '', key = 'auto') {
  if (key === 'none') return null;
  if (key && key !== 'auto') return STYLE_PRESETS.find((s) => s.key === key) || null;
  const t = String(text || '').toLowerCase();
  let best = null;
  let hits = 0;
  for (const s of STYLE_PRESETS) {
    const n = s.keywords.reduce((acc, k) => acc + (t.includes(k.toLowerCase()) ? 1 : 0), 0);
    if (n > hits) {
      hits = n;
      best = s;
    }
  }
  return best;
}
