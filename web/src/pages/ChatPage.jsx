import { useEffect, useRef, useState } from 'react';
import * as api from '../api.js';
import { addCanvasImage } from '../canvasStore.js';
import { loadMessages, saveMessages } from '../chatStore.js';
import { logo, logoSmallSrc } from '../logo.js';
import {
  IconDownload, IconCanvas, IconCopy, IconCheck, IconClose, IconChevron,
  IconRetry, IconAlert, IconArrowRight, IconArrowDown, IconPlus, RatioGlyph, IconBrush,
} from '../components/icons.jsx';
import InpaintEditor from '../components/InpaintEditor.jsx';

const MODEL_NAME = 'Qwen-Image 2.1';
const MAX_REFS = 5;
const MIN_STEPS = 4;
const MAX_STEPS = 50;

const STEP_PRESETS = [
  { label: '快速', value: 12 },
  { label: '标准', value: 25 },
  { label: '精细', value: 40 },
];

// 风格列表由后端 /api/styles 提供，这里只是接口不可用时的兜底
const STYLE_FALLBACK = {
  auto: { key: 'auto', label: '自动匹配', desc: '按提示词里的风格关键词挑选 LoRA' },
  none: { key: 'none', label: '不启用 LoRA', desc: '使用底模原始风格' },
  presets: [
    { key: 'comic', label: '国漫漫画', desc: '国漫分镜、动画插画、绘本感' },
    { key: 'poster', label: '海报设计', desc: '海报主视觉、版式、封面、宣传图' },
    { key: 'culture', label: '文创牌卡', desc: '复古插画牌卡、周边、国潮包装' },
    { key: 'infographic', label: '国风插画', desc: '国风人物信息图、宋韵、水墨' },
  ],
};

// key 与后端约定保持一致；width/height 均为 16 对齐
const SIZE_GROUPS = [
  {
    ratio: 'auto',
    label: '自动',
    options: [{ key: 'auto', label: '跟随参考图' }],
  },
  {
    ratio: '1:1',
    label: '1:1',
    options: [
      { key: '1024x1024', label: '1K', width: 1024, height: 1024 },
      { key: '1536x1536', label: '1.5K', width: 1536, height: 1536 },
      { key: '2048x2048', label: '2K', width: 2048, height: 2048 },
    ],
  },
  {
    ratio: '16:9',
    label: '16:9',
    options: [
      { key: '1280x720', label: '720p', width: 1280, height: 720 },
      { key: '1920x1088', label: '1080p', width: 1920, height: 1088 },
      { key: '2560x1440', label: '2K', width: 2560, height: 1440 },
      { key: '3840x2160', label: '4K', width: 3840, height: 2160, slow: true },
    ],
  },
  {
    ratio: '9:16',
    label: '9:16',
    options: [
      { key: '720x1280', label: '720p', width: 720, height: 1280 },
      { key: '1088x1920', label: '1080p', width: 1088, height: 1920 },
      { key: '1440x2560', label: '2K', width: 1440, height: 2560 },
      { key: '2160x3840', label: '4K', width: 2160, height: 3840, slow: true },
    ],
  },
  {
    ratio: '4:3',
    label: '4:3',
    options: [
      { key: '1024x768', label: '1K', width: 1024, height: 768 },
      { key: '1600x1200', label: '1.5K', width: 1600, height: 1200 },
      { key: '2048x1536', label: '2K', width: 2048, height: 1536 },
    ],
  },
  {
    ratio: '3:4',
    label: '3:4',
    options: [
      { key: '768x1024', label: '1K', width: 768, height: 1024 },
      { key: '1200x1600', label: '1.5K', width: 1200, height: 1600 },
      { key: '1536x2048', label: '2K', width: 1536, height: 2048 },
    ],
  },
  {
    ratio: '3:2',
    label: '3:2',
    options: [
      { key: '1536x1024', label: '1.5K', width: 1536, height: 1024 },
      { key: '2304x1536', label: '2.3K', width: 2304, height: 1536 },
    ],
  },
  {
    ratio: '2:3',
    label: '2:3',
    options: [
      { key: '1024x1536', label: '1.5K', width: 1024, height: 1536 },
      { key: '1536x2304', label: '2.3K', width: 1536, height: 2304 },
    ],
  },
];
const SIZE_PRESETS = SIZE_GROUPS.flatMap((g) => g.options);
const AUTO_SIZE = SIZE_PRESETS[0];

// 欢迎页示例：点击即可带入提示词
const EXAMPLES = [
  {
    tag: '产品海报',
    size: '1920x1088',
    title: '商业摄影 · 产品图',
    prompt: '一瓶磨砂质感的香水放在浅米色石台上，柔和的侧光，背景有淡淡的光斑，上方留出空白用于排版，商业摄影，细节锐利',
  },
  {
    tag: '人物插画',
    size: '1024x1024',
    title: '手绘水彩 · 头像',
    prompt: '手绘水彩风格的女孩头像，短发，温暖的午后光线，背景是淡黄色的几何色块，笔触松弛，留白自然',
  },
  {
    tag: '建筑空间',
    size: '1536x1024',
    title: '极简主义 · 空间摄影',
    prompt: '极简主义的混凝土住宅，午后阳光透过格栅在墙面留下条纹阴影，画面安静，广角，建筑杂志摄影',
  },
  {
    tag: '参考图改图',
    size: null,
    title: '保持主体 · 更换场景',
    prompt: '保持参考图中人物的外观和服装，改为站在雨后的街头，霓虹灯反射在地面，电影感，浅景深',
    needsRef: true,
  },
  {
    tag: '图像修复',
    size: '1920x1088',
    title: '超清修复 · 模糊照片变清晰',
    prompt: '把这张模糊的照片修复成清晰自然的高清照片，保留人物相貌、构图和色彩',
    needsRef: true,
    style: 'restore',
  },
];

export default function ChatPage({ onUseOnCanvas, incomingRef, onIncomingRefConsumed }) {
  const [messages, setMessages] = useState(loadMessages);
  useEffect(() => {
    saveMessages(messages);
  }, [messages]);
  const [text, setText] = useState('');
  const [steps, setSteps] = useState(25);
  // 默认使用固定尺寸，用户可自由选择；不再默认“跟随参考图”
  const [sizeKey, setSizeKey] = useState('1024x1024');
  const [ratioPick, setRatioPick] = useState(null); // 尺寸面板当前选中的比例页签
  const [refs, setRefs] = useState(() => Array(MAX_REFS).fill(null)); // [{name,url,pending?}|null]

  // 从无限画布「作为参考图」回来：把画布图片放进第一个空参考图槽位
  useEffect(() => {
    if (!incomingRef) return undefined;
    const idx = refs.findIndex((r) => !r);
    if (idx === -1) {
      setError(`参考图已满（最多 ${MAX_REFS} 张），请先移除一张后再从画布添加`);
    } else {
      setRefs((prev) => {
        const next = prev.slice();
        next[idx] = { name: incomingRef.name, url: incomingRef.url };
        return next;
      });
      setError('');
    }
    onIncomingRefConsumed?.();
    return undefined;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incomingRef]);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null);
  const [error, setError] = useState('');
  const [sizeOpen, setSizeOpen] = useState(false);
  const [stepsOpen, setStepsOpen] = useState(false);
  const [styleOpen, setStyleOpen] = useState(false);
  const [styleKey, setStyleKey] = useState('auto');
  const [styleList, setStyleList] = useState(STYLE_FALLBACK);
  const [dragging, setDragging] = useState(false);
  const [lightbox, setLightbox] = useState(null); // {url,name}
  const [inpaint, setInpaint] = useState(null); // 已确认的重绘任务 {imageName,maskName,previewUrl,width,height,grow}
  const [inpaintSource, setInpaintSource] = useState(null); // 编辑器正在打开的原图 {url,name}
  const [inpaintOpen, setInpaintOpen] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [atBottom, setAtBottom] = useState(true);

  const nextId = useRef(messages.reduce((mx, m) => Math.max(mx, Number(m.id) || 0), 0) + 1);
  const fileRef = useRef(null);
  const inpaintFileRef = useRef(null);
  const textareaRef = useRef(null);
  const wsRef = useRef(null);
  const scrollRef = useRef(null);
  const stickRef = useRef(true);

  const selectedSize = SIZE_PRESETS.find((o) => o.key === sizeKey) || AUTO_SIZE;
  const activeRatio =
    ratioPick ?? (SIZE_GROUPS.find((g) => g.options.some((o) => o.key === sizeKey))?.ratio ?? 'auto');
  const activeGroup = SIZE_GROUPS.find((g) => g.ratio === activeRatio) || SIZE_GROUPS[0];
  const styleOptions = [styleList.auto, styleList.none, ...styleList.presets];
  const selectedStyle = styleOptions.find((s) => s.key === styleKey) || styleList.auto;
  const refCount = refs.filter(Boolean).length;
  function renderStyleItem(s) {
    return (
      <button
        type="button"
        key={s.key}
        className={`style-item ${styleKey === s.key ? 'active' : ''}`}
        onClick={() => { setStyleKey(s.key); setStyleOpen(false); }}
      >
        <span className="style-copy"><b>{s.label}</b><small>{s.desc}</small></span>
        {styleKey === s.key && <IconCheck />}
      </button>
    );
  }

  useEffect(() => {
    let alive = true;
    api.styles().then((s) => { if (alive && s?.presets?.length) setStyleList(s); }).catch(() => {});
    return () => { alive = false; };
  }, []);

  // 生成过程中每秒刷新一次，用于显示“已用时”
  useEffect(() => {
    if (!busy) return undefined;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  // 只有当用户停在底部附近时才自动跟随滚动
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (stickRef.current) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }, [messages, progress]);

  useEffect(() => () => wsRef.current?.close(), []);

  // 大图预览：Esc 关闭
  useEffect(() => {
    if (!lightbox) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') setLightbox(null);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [lightbox]);

  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    stickRef.current = near;
    setAtBottom(near);
  }

  function jumpToBottom() {
    stickRef.current = true;
    setAtBottom(true);
    const el = scrollRef.current;
    el?.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
  }

  // ---- 参考图 ----
  async function uploadToSlot(file, idx) {
    const preview = URL.createObjectURL(file);
    setRefs((prev) => prev.map((r, i) => (i === idx ? { name: file.name, url: preview, pending: true } : r)));
    try {
      const res = await api.uploadImage(file);
      if (!res?.name) throw new Error('服务端未返回文件名');
      const entry = { name: res.name, url: api.imageUrl(res.name, res.subfolder || '', 'input') };
      URL.revokeObjectURL(preview);
      setRefs((prev) => prev.map((r, i) => (i === idx ? entry : r)));
    } catch (e) {
      URL.revokeObjectURL(preview);
      setRefs((prev) => prev.map((r, i) => (i === idx ? null : r)));
      setError(`参考图上传失败（${file.name || '粘贴图片'}）：${e.message}`);
    }
  }

  // 微信/截图/剪贴板来源的 File 常常 type 为空且无扩展名，
  // 不能再只用 type.startsWith('image/') 过滤，否则会被静默丢弃。
  const IMG_EXT = /\.(png|jpe?g|webp|bmp|gif|tiff?|heic|avif)$/i;
  function isImageFile(f) {
    if (!f) return false;
    if (f.type) return f.type.startsWith('image/') || f.type === 'application/octet-stream';
    return IMG_EXT.test(f.name || '') || f instanceof Blob;
  }

  function addFiles(fileList) {
    const all = Array.from(fileList || []).filter(Boolean);
    if (!all.length) return;
    const files = all.filter(isImageFile);
    if (!files.length) {
      setError('未能识别为图片，请点「参考图」选择图片文件，或直接粘贴截图。');
      return;
    }
    setError('');
    const free = [];
    refs.forEach((r, i) => {
      if (!r && free.length < files.length) free.push(i);
    });
    if (!free.length) {
      setError(`最多上传 ${MAX_REFS} 张参考图，请先移除已有图片`);
      return;
    }
    if (free.length < files.length) setError(`最多上传 ${MAX_REFS} 张参考图，多出的图片未添加`);
    files.slice(0, free.length).forEach((f, k) => uploadToSlot(f, free[k]));
  }

  function clearRef(idx) {
    setRefs((prev) => prev.map((r, i) => (i === idx ? null : r)));
  }

  function imagesFromRefs(list) {
    const images = {};
    list.forEach((r, i) => {
      if (r && !r.pending) images[`image_${i + 1}`] = r.name;
    });
    return images;
  }

  // ---- 局部重绘 ----
  function openInpaint(source) {
    setError('');
    setInpaintSource(source);
    setInpaintOpen(true);
  }

  // 编辑器确认后：上传原图 + 遮罩，挂到输入框上等待提交
  async function applyInpaint({ image, mask, width, height, grow, name }) {
    setInpaintOpen(false);
    const previewUrl = URL.createObjectURL(image);
    setInpaint({ pending: true, previewUrl, width, height, grow });
    try {
      const [b, m] = await Promise.all([api.uploadImage(image), api.uploadImage(mask)]);
      setInpaint({
        imageName: b.name || image.name,
        maskName: m.name || mask.name,
        previewUrl,
        width,
        height,
        grow,
        name,
      });
      textareaRef.current?.focus();
    } catch (e) {
      URL.revokeObjectURL(previewUrl);
      setInpaint(null);
      setError(`重绘图片上传失败：${e.message}`);
    }
  }

  function clearInpaint() {
    if (inpaint?.previewUrl) URL.revokeObjectURL(inpaint.previewUrl);
    setInpaint(null);
  }

  const inpaintParams = inpaint && !inpaint.pending
    ? { inpaint_image: inpaint.imageName, inpaint_mask: inpaint.maskName, inpaint_grow: inpaint.grow }
    : null;

  // ---- 生成 ----
  async function submit(overrides = {}) {
    if (busy) return;
    const prompt = (overrides.prompt ?? text).trim();
    if (!prompt) return;
    const stepVal = overrides.steps ?? Number(steps);
    const size = overrides.size ?? selectedSize;
    const styleVal = overrides.style ?? styleKey;
    const images = overrides.images ?? imagesFromRefs(refs);
    const retryId = overrides.retryId;
    // 局部重绘时输出尺寸跟随原图，不再传宽高
    const ip = overrides.inpaint ?? inpaintParams;
    const ipMeta = ip ? overrides.inpaintMeta ?? inpaint : null;

    setError('');
    setBusy(true);
    setProgress(null);
    setSizeOpen(false);
    setStepsOpen(false);
    setStyleOpen(false);
    stickRef.current = true;

    const id = nextId.current++;
    const aiMsg = {
      id,
      role: 'ai',
      status: 'loading',
      images: [],
      startedAt: Date.now(),
      meta: {
        steps: stepVal,
        width: ipMeta?.width ?? size.width,
        height: ipMeta?.height ?? size.height,
        prompt,
        images,
        sizeKey: size.key,
        style: styleVal,
        styleLabel: styleOptions.find((s) => s.key === styleVal)?.label || '',
        inpaint: ip ? { files: ip, previewUrl: ipMeta.previewUrl, width: ipMeta.width, height: ipMeta.height } : null,
      },
    };
    if (retryId) {
      setMessages((m) => m.map((x) => (x.id === retryId ? aiMsg : x)));
    } else {
      const userMsg = {
        id: nextId.current++,
        role: 'user',
        text: prompt,
        refs: refs.filter(Boolean).map((r) => ({ name: r.name, url: r.url })),
        inpaint: aiMsg.meta.inpaint,
      };
      setMessages((m) => [...m, userMsg, aiMsg]);
      setText('');
    }

    try {
      const ws = api.openProgressWs(
        (msg) => {
          if (msg?.type === 'progress') setProgress(msg);
        },
        () => {},
        () => {}
      );
      wsRef.current = ws;

      const { prompt_id } = await api.generate({
        text: prompt,
        steps: stepVal,
        style: styleVal,
        ...(ip || { width: size.width, height: size.height }),
        ...images,
      });

      // 轮询历史直到出图（高分辨率 / 冷编译可能较久，最长等待 60 分钟）
      let outputs = [];
      for (let i = 0; i < 1800; i++) {
        await sleep(2000);
        const history = await api.getHistory(prompt_id);
        outputs = api.extractOutputs(history, prompt_id);
        if (outputs.length > 0) break;
      }

      ws.close();

      if (outputs.length === 0) {
        throw new Error('等待超时，未获取到图片');
      }

      const imgs = outputs.map((o) => ({
        name: o.filename,
        url: api.imageUrl(o.filename, o.subfolder, o.type),
      }));
      const cost = ((Date.now() - aiMsg.startedAt) / 1000).toFixed(1);
      setMessages((m) =>
        m.map((x) => (x.id === id ? { ...x, status: 'done', images: imgs, cost } : x))
      );
    } catch (e) {
      setMessages((m) =>
        m.map((x) => (x.id === id ? { ...x, status: 'error', error: e.message } : x))
      );
    } finally {
      setBusy(false);
      setProgress(null);
      wsRef.current = null;
    }
  }

  function useExample(ex) {
    setText(ex.prompt);
    if (ex.size) setSizeKey(ex.size);
    if (ex.style) setStyleKey(ex.style);
    textareaRef.current?.focus();
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    addFiles(e.dataTransfer?.files);
  }

  function handleDragOver(e) {
    if (e.dataTransfer?.types?.includes('Files')) {
      e.preventDefault();
      setDragging(true);
    }
  }

  function handleDragLeave(e) {
    if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false);
  }

  function handlePaste(e) {
    const cd = e.clipboardData;
    if (!cd) return;
    // 优先从 items 取（截图/拖拽常带 kind=file），再从 files 兜底；
    // 部分来源 type 为空字符串，也当作图片接受，避免漏掉剪贴板截图。
    let files = Array.from(cd.items || [])
      .filter((it) => it.kind === 'file')
      .map((it) => it.getAsFile())
      .filter((f) => f && (!f.type || f.type.startsWith('image/')));
    if (!files.length) {
      files = Array.from(cd.files || []).filter((f) => !f.type || f.type.startsWith('image/'));
    }
    if (files.length) {
      e.preventDefault();
      addFiles(files);
      textareaRef.current?.focus();
    }
  }

  const sizePillLabel = selectedSize.width
    ? `${selectedSize.label} · ${selectedSize.width}×${selectedSize.height}`
    : '跟随参考图';
  const stepsPct = ((Number(steps) - MIN_STEPS) / (MAX_STEPS - MIN_STEPS)) * 100;
  const canGenerate = Boolean(text.trim()) && !busy;

  return (
    <div className="chat-page">
      <header className="page-top">
        <div className="page-top-left">
          <h1 className="page-title">对话生图</h1>
          <span className="page-sub">描述画面，按需添加参考图，即可生成图片</span>
        </div>
        <span className="top-pill">
          <span className="top-pill-dot" />
          {MODEL_NAME}
        </span>
      </header>

      <div className="chat-body">
        <div className="chat-scroll" ref={scrollRef} onScroll={handleScroll}>
          {messages.length === 0 && (
            <div className="welcome">
              <div className="hero-mark">
                <span className="hero-glow" />
                <img src={logo} alt="惠大马良" className="welcome-logo" />
              </div>
              <h2 className="welcome-title">你想画点什么？</h2>
              <p className="welcome-text">写下画面描述即可开始；也可以拖入或粘贴图片作为参考。</p>
              <div className="example-grid">
                {EXAMPLES.map((ex) => (
                  <button type="button" className="example-card" key={ex.title} onClick={() => useExample(ex)}>
                    <span className="example-top">
                      <span className="example-tag">{ex.tag}</span>
                      {ex.needsRef && <span className="example-tag muted">需参考图</span>}
                    </span>
                    <b className="example-title">{ex.title}</b>
                    <span className="example-prompt">{ex.prompt}</span>
                    <span className="example-use">使用这条提示词 <IconArrowRight /></span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) =>
            m.role === 'user' ? (
              <div className="msg-row user" key={m.id}>
                <div className="user-bubble">
                  {m.inpaint && (
                    <div className="bubble-inpaint" title="在这张图上做局部重绘">
                      <img src={m.inpaint.previewUrl} alt="重绘底图" />
                      <span>局部重绘 · {m.inpaint.width}×{m.inpaint.height}</span>
                    </div>
                  )}
                  {m.refs?.length > 0 && (
                    <div className="bubble-refs">
                      {m.refs.map((r, j) => (
                        <img src={r.url} alt={`参考图 ${j + 1}`} key={`${r.url}-${j}`} />
                      ))}
                    </div>
                  )}
                  <div>{m.text}</div>
                </div>
              </div>
            ) : (
              <div className="msg-row ai" key={m.id}>
                <div className="ai-avatar"><img src={logoSmallSrc} alt="" /></div>
                <div className="result-card">
                  {m.status === 'loading' && (
                    <LoadingCard meta={m.meta} progress={progress} now={now} startedAt={m.startedAt} />
                  )}

                  {m.status === 'error' && (
                    <div className="result-error">
                      <span className="error-icon"><IconAlert /></span>
                      <div className="error-body">
                        <b>生成失败</b>
                        <span>{m.error}</span>
                      </div>
                      <button
                        type="button"
                        className="ghost-btn"
                        disabled={busy}
                        onClick={() =>
                          submit({
                            prompt: m.meta.prompt,
                            steps: m.meta.steps,
                            size: SIZE_PRESETS.find((o) => o.key === m.meta.sizeKey) || AUTO_SIZE,
                            images: m.meta.images,
                            style: m.meta.style ?? 'auto',
                            inpaint: m.meta.inpaint?.files,
                            inpaintMeta: m.meta.inpaint,
                            retryId: m.id,
                          })
                        }
                      >
                        <IconRetry /> 重试
                      </button>
                    </div>
                  )}

                  {m.status === 'done' && (
                    <>
                      {m.images.map((img, j) => (
                        <ResultImage
                          key={img.url}
                          img={img}
                          meta={m.meta}
                          cost={m.cost}
                          onPreview={setLightbox}
                          onCanvas={onUseOnCanvas}
                          onInpaint={openInpaint}
                        />
                      ))}
                    </>
                  )}
                </div>
              </div>
            )
          )}
        </div>

        {!atBottom && messages.length > 0 && (
          <button type="button" className="jump-btn" onClick={jumpToBottom}>
            <IconArrowDown /> 最新
          </button>
        )}
      </div>

      <div
        className={`composer-wrap ${dragging ? 'dragging' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onPaste={handlePaste}
      >
        {dragging && <div className="drop-mask">松开鼠标，添加为参考图</div>}
        <div className="composer">
          <textarea
            ref={textareaRef}
            className="prompt-input"
            placeholder={inpaint
              ? '描述重绘区域里要画的内容…（Enter 生成，Shift + Enter 换行）'
              : '描述你想生成的画面…（Enter 生成，Shift + Enter 换行）'}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            rows={3}
          />

          {refCount > 0 && (
            <div className="ref-row">
              {refs.map((r, idx) =>
                r ? (
                  <div className="ref-thumb" key={idx} title={r.name}>
                    <img src={r.url} alt={`参考图 ${idx + 1}`} />
                    {r.pending && <span className="ref-pending"><span className="spinner spinner-xs" /></span>}
                    <span className="ref-tag">{idx + 1}</span>
                    <button
                      type="button"
                      className="ref-clear"
                      onClick={() => clearRef(idx)}
                      aria-label={`移除参考图 ${idx + 1}`}
                    >
                      <IconClose />
                    </button>
                  </div>
                ) : null
              )}
            </div>
          )}

          {inpaint && (
            <div className="inpaint-chip">
              <div className="inpaint-chip-thumb">
                <img src={inpaint.previewUrl} alt="重绘底图" />
                {inpaint.pending && <span className="ref-pending"><span className="spinner spinner-xs" /></span>}
              </div>
              <div className="inpaint-chip-copy">
                <b>局部重绘</b>
                <small>{inpaint.pending ? '上传中…' : `输出跟随原图 ${inpaint.width}×${inpaint.height} · 边缘扩展 ${inpaint.grow}`}</small>
              </div>
              <div className="inpaint-chip-actions">
                <button type="button" className="ghost-btn" onClick={() => openInpaint({ url: inpaint.previewUrl, name: inpaint.name })} disabled={inpaint.pending}>
                  重涂
                </button>
                <button type="button" className="ref-clear" onClick={clearInpaint} aria-label="取消局部重绘">
                  <IconClose />
                </button>
              </div>
            </div>
          )}

          {error && <div className="composer-error"><IconAlert /> {error}</div>}

          <div className="composer-bar">
            <div className="composer-tools">
              <button
                type="button"
                className="tool-pill"
                onClick={() => fileRef.current?.click()}
                disabled={refCount >= MAX_REFS}
                title={`添加参考图（最多 ${MAX_REFS} 张，可拖入或粘贴图片）`}
              >
                <IconPlus />
                参考图
                <span className="pill-num">{refCount}/{MAX_REFS}</span>
              </button>
              <input
                ref={fileRef}
                type="file"
                accept="image/*,.jpg,.jpeg,.png,.webp,.bmp,.gif,.heic,.avif"
                multiple
                hidden
                onChange={(e) => {
                  addFiles(e.target.files);
                  e.target.value = '';
                }}
              />

              <button
                type="button"
                className={`tool-pill ${inpaint ? 'is-on' : ''}`}
                onClick={() => inpaintFileRef.current?.click()}
                disabled={busy}
                title="局部重绘：上传图片并涂抹要修改的区域"
              >
                <IconBrush />
                局部重绘
              </button>
              <input
                ref={inpaintFileRef}
                type="file"
                accept="image/*,.jpg,.jpeg,.png,.webp,.bmp,.gif,.heic,.avif"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  e.target.value = '';
                  if (f) openInpaint({ url: URL.createObjectURL(f), name: f.name });
                }}
              />

              <Popover open={sizeOpen} onClose={() => setSizeOpen(false)} width={380}>
                <button
                  type="button"
                  className={`tool-pill ${sizeOpen ? 'is-open' : ''}`}
                  onClick={() => { if (!inpaint) { setSizeOpen((o) => !o); setStepsOpen(false); setStyleOpen(false); } }}
                  disabled={Boolean(inpaint)}
                  title={inpaint ? '局部重绘时输出尺寸跟随原图' : '选择输出尺寸'}
                >
                  <RatioGlyph ratio={inpaint ? 'auto' : selectedSize.width ? activeGroup.ratio : 'auto'} />
                  <span className="pill-label">{inpaint ? '尺寸跟随原图' : sizePillLabel}</span>
                  {!inpaint && <IconChevron className="chev" />}
                </button>
                {sizeOpen && (
                  <div className="popover-panel size-panel">
                    <div className="panel-title">画幅比例</div>
                    <div className="ratio-grid">
                      {SIZE_GROUPS.map((g) => (
                        <button
                          type="button"
                          key={g.ratio}
                          className={`ratio-item ${activeRatio === g.ratio ? 'active' : ''}`}
                          onClick={() => setRatioPick(g.ratio)}
                        >
                          <RatioGlyph ratio={g.ratio} size={18} />
                          <span>{g.label}</span>
                        </button>
                      ))}
                    </div>
                    <div className="panel-title">分辨率</div>
                    <div className="chip-row">
                      {activeGroup.options.map((o) => (
                        <button
                          type="button"
                          key={o.key}
                          className={`chip ${sizeKey === o.key ? 'active' : ''}`}
                          onClick={() => { setSizeKey(o.key); setSizeOpen(false); }}
                        >
                          <b>{o.label}</b>
                          {o.width && <small>{o.width}×{o.height}</small>}
                        </button>
                      ))}
                    </div>
                    {selectedSize.slow && <p className="panel-note">4K 超高清已开放，像素量大、耗时较长，适合出图定稿。</p>}
                  </div>
                )}
              </Popover>

              <Popover open={stepsOpen} onClose={() => setStepsOpen(false)} width={304}>
                <button
                  type="button"
                  className={`tool-pill ${stepsOpen ? 'is-open' : ''}`}
                  onClick={() => { setStepsOpen((o) => !o); setSizeOpen(false); setStyleOpen(false); }}
                  title="调整采样步数"
                >
                  步数
                  <b className="pill-num">{steps}</b>
                  <IconChevron className="chev" />
                </button>
                {stepsOpen && (
                  <div className="popover-panel steps-panel">
                    <div className="steps-head">
                      <span>采样步数</span>
                      <b>{steps}</b>
                    </div>
                    <input
                      type="range"
                      className="range"
                      min={MIN_STEPS}
                      max={MAX_STEPS}
                      value={steps}
                      onChange={(e) => setSteps(Number(e.target.value))}
                      style={{ background: `linear-gradient(90deg, var(--accent) ${stepsPct}%, var(--line) ${stepsPct}%)` }}
                    />
                    <div className="chip-row">
                      {STEP_PRESETS.map((p) => (
                        <button
                          type="button"
                          key={p.value}
                          className={`chip ${steps === p.value ? 'active' : ''}`}
                          onClick={() => setSteps(p.value)}
                        >
                          <b>{p.label}</b>
                          <small>{p.value} 步</small>
                        </button>
                      ))}
                    </div>
                    <p className="panel-note">步数越高细节越丰富，耗时也越长；25 步适合大多数场景。</p>
                  </div>
                )}
              </Popover>

              <Popover open={styleOpen} onClose={() => setStyleOpen(false)} width={310}>
                <button
                  type="button"
                  className={`tool-pill ${styleOpen ? 'is-open' : ''}`}
                  onClick={() => { setStyleOpen((o) => !o); setSizeOpen(false); setStepsOpen(false); }}
                  title="选择风格 LoRA"
                >
                  风格
                  <span className="pill-label">{selectedStyle.label}</span>
                  <IconChevron className="chev" />
                </button>
                {styleOpen && (
                  <div className="popover-panel style-panel">
                    <div className="panel-title">风格 LoRA</div>
                    <div className="style-list">
                      {styleOptions.filter((s) => !s.group).map(renderStyleItem)}
                      {[...new Set(styleList.presets.map((s) => s.group).filter(Boolean))].map((g) => (
                        <div className="style-group" key={g}>
                          <div className="style-group-title">{g}</div>
                          {styleOptions.filter((s) => s.group === g).map(renderStyleItem)}
                        </div>
                      ))}
                    </div>
                    <p className="panel-note">自动匹配按提示词里的风格关键词选 LoRA，并自动补触发词。每种风格在首次使用时需要编译一次，之后同样很快。「超清修复」需先在参考图里放入要修复的照片，建议输出约 2MP（如 1920×1088）。</p>
                  </div>
                )}
              </Popover>
            </div>

            <div className="composer-actions">
              <span className="kbd-hint"><kbd>Enter</kbd> 生成 · <kbd>Shift</kbd>+<kbd>Enter</kbd> 换行</span>
              <button type="button" className="primary-btn" disabled={!canGenerate} onClick={() => submit()}>
                {busy ? (<><span className="spinner spinner-sm" />生成中…</>) : (<><span className="btn-dot" />生成图片</>)}
              </button>
            </div>
          </div>
        </div>
        <p className="composer-foot">图片由 AI 生成，新尺寸首次使用时需要预热，会稍慢一些。</p>
      </div>

      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)} role="dialog" aria-modal="true">
          <button type="button" className="lightbox-close" aria-label="关闭预览"><IconClose /></button>
          <img src={lightbox.url} alt={lightbox.name} onClick={(e) => e.stopPropagation()} />
          <a className="lightbox-download ghost-btn" href={lightbox.url} download={lightbox.name} onClick={(e) => e.stopPropagation()}>
            <IconDownload /> 下载原图
          </a>
        </div>
      )}

      <InpaintEditor
        open={inpaintOpen}
        source={inpaintSource}
        onClose={() => setInpaintOpen(false)}
        onApply={applyInpaint}
      />
    </div>
  );
}

/** 弹层容器：负责“点击外部 / Esc 关闭”，子元素里放触发按钮和面板 */
function Popover({ open, onClose, width, children }) {
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => {
      if (ref.current && !ref.current.contains(e.target)) onClose();
    };
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open, onClose]);

  return (
    <div className="popover-wrap" ref={ref} style={{ '--panel-w': `${width}px` }}>
      {children}
    </div>
  );
}

function LoadingCard({ meta, progress, now, startedAt }) {
  const ar = meta?.width && meta?.height ? meta.width / meta.height : 1;
  const pct = progress?.max ? Math.min(100, Math.round((Number(progress.value) / Number(progress.max)) * 100)) : null;
  const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000));
  let statusText;
  if (progress) {
    statusText = `采样中 · 第 ${progress.value ?? 0} / ${progress.max ?? '?'} 步`;
  } else if (elapsed > 8) {
    statusText = '正在准备（首次使用该尺寸或提示词需要预热）…';
  } else {
    statusText = '已提交，正在排队…';
  }

  return (
    <div className="result-loading">
      <div className="result-skeleton" style={{ '--ar': ar }}>
        <div className="skeleton-center">
          <b>{pct !== null ? `${pct}%` : '生成中'}</b>
          <span>{statusText}</span>
        </div>
      </div>
      <div className="loading-row">
        <span className="spinner" />
        <span>{statusText}</span>
        <span className="loading-time">已用时 {elapsed}s</span>
      </div>
      {pct !== null && (
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        </div>
      )}
    </div>
  );
}

function ResultImage({ img, meta, cost, onPreview, onCanvas, onInpaint }) {
  const [copied, setCopied] = useState(false);

  async function copyPrompt() {
    try {
      await navigator.clipboard.writeText(meta?.prompt || '');
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* 剪贴板不可用时忽略 */
    }
  }

  return (
    <div className="result-image">
      <div className="result-frame" onClick={() => onPreview(img)} title="点击查看大图">
        <img src={img.url} alt={img.name} loading="lazy" />
        <span className="frame-zoom">查看大图</span>
      </div>
      <div className="result-actions">
        <a className="ghost-btn" href={img.url} download={img.name}><IconDownload /> 下载</a>
        <button
          type="button"
          className="ghost-btn"
          onClick={() => { addCanvasImage(img); onCanvas?.(img); }}
        >
          <IconCanvas /> 放到画布
        </button>
        {onInpaint && (
          <button type="button" className="ghost-btn" onClick={() => onInpaint({ url: img.url, name: img.name })} title="在这张图上涂抹区域进行局部重绘">
            <IconBrush /> 局部重绘
          </button>
        )}
        <button type="button" className="ghost-btn" onClick={copyPrompt}>
          {copied ? <IconCheck /> : <IconCopy />} {copied ? '已复制' : '复制提示词'}
        </button>
        <span className="result-meta">
          {meta?.inpaint ? '局部重绘' : `${meta?.steps ?? ''} 步`}
          {meta?.width ? ` · ${meta.width}×${meta.height}` : ' · 跟随参考图'}
          {meta?.styleLabel ? ` · ${meta.styleLabel}` : ''}
          {cost ? ` · ${cost}s` : ''}
        </span>
      </div>
    </div>
  );
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}
