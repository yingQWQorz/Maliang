// 局部重绘编辑器：在原图上涂抹出需要重新生成的区域（白色 = 重绘），
// 导出两张 PNG（原图 + 黑白遮罩），由父组件上传后交给后端的 inpaint 工作流。
import { useEffect, useRef, useState } from 'react';
import { IconClose, IconCheck, IconRetry, IconTrash, IconAlert } from './icons.jsx';

const MAX_SIDE = 2048; // 原图长边上限，避免重绘时显存和耗时过大
const MASK_COLOR = 'rgba(255, 176, 46, 0.55)'; // 涂抹区域在界面上的半透明颜色
const UNDO_LIMIT = 20;

function align16(v) {
  return Math.max(16, Math.round(v / 16) * 16);
}

function canvasToBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

/**
 * @param {object} props
 * @param {boolean} props.open
 * @param {{url:string,name:string}|null} props.source 原图地址（接口图片或本地预览）
 * @param {() => void} props.onClose
 * @param {(payload:{image:Blob,mask:Blob,width:number,height:number,grow:number,name:string}) => void} props.onApply
 */
export default function InpaintEditor({ open, source, onClose, onApply }) {
  const baseRef = useRef(null); // 原图（原生分辨率）
  const maskRef = useRef(null); // 黑白遮罩（原生分辨率）
  const viewRef = useRef(null); // 界面显示：原图 + 遮罩着色
  const tintRef = useRef(null); // 着色层（离屏）
  const wrapRef = useRef(null);
  const drawingRef = useRef(false);
  const lastRef = useRef(null);
  const undoRef = useRef([]);
  const [ready, setReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [brush, setBrush] = useState(36);
  const [erase, setErase] = useState(false);
  const [grow, setGrow] = useState(6);
  const [dirty, setDirty] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [size, setSize] = useState({ width: 0, height: 0 });

  // 遮罩画到显示画布上：已涂抹区域（不透明像素）涂成半透明颜色
  function renderView() {
    const view = viewRef.current;
    const base = baseRef.current;
    const mask = maskRef.current;
    if (!view || !base || !mask) return;
    // 着色层 = 遮罩形状 × 半透明颜色，再叠在原图上
    if (!tintRef.current) {
      tintRef.current = document.createElement('canvas');
      tintRef.current.width = base.width;
      tintRef.current.height = base.height;
    }
    const tint = tintRef.current;
    const tctx = tint.getContext('2d');
    tctx.globalCompositeOperation = 'source-over';
    tctx.clearRect(0, 0, tint.width, tint.height);
    tctx.drawImage(mask, 0, 0);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = MASK_COLOR;
    tctx.fillRect(0, 0, tint.width, tint.height);
    const ctx = view.getContext('2d');
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(0, 0, view.width, view.height);
    ctx.drawImage(base, 0, 0);
    ctx.drawImage(tint, 0, 0);
  }

  function snapshot() {
    const mask = maskRef.current;
    if (!mask) return;
    undoRef.current.push(mask.getContext('2d').getImageData(0, 0, mask.width, mask.height));
    if (undoRef.current.length > UNDO_LIMIT) undoRef.current.shift();
    setCanUndo(true);
  }

  function pointFromEvent(e) {
    const view = viewRef.current;
    const r = view.getBoundingClientRect();
    return {
      x: ((e.clientX - r.left) / r.width) * view.width,
      y: ((e.clientY - r.top) / r.height) * view.height,
      scale: view.width / r.width,
    };
  }

  function strokeTo(p) {
    const mask = maskRef.current;
    const ctx = mask.getContext('2d');
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(2, brush * p.scale);
    // 橡皮擦用 destination-out 抹掉透明度，画笔叠加不透明白色
    ctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
    ctx.strokeStyle = '#fff';
    ctx.fillStyle = '#fff';
    const from = lastRef.current;
    if (from) {
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(p.x, p.y, ctx.lineWidth / 2, 0, Math.PI * 2);
      ctx.fill();
    }
    lastRef.current = p;
  }

  function onPointerDown(e) {
    if (!ready || e.button !== 0) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    snapshot();
    drawingRef.current = true;
    lastRef.current = null;
    strokeTo(pointFromEvent(e));
    renderView();
    setDirty(true);
  }

  function onPointerMove(e) {
    if (!drawingRef.current) return;
    strokeTo(pointFromEvent(e));
    renderView();
  }

  function onPointerUp() {
    drawingRef.current = false;
    lastRef.current = null;
  }

  function undo() {
    const mask = maskRef.current;
    const prev = undoRef.current.pop();
    if (!mask || !prev) return;
    mask.getContext('2d').putImageData(prev, 0, 0);
    setCanUndo(undoRef.current.length > 0);
    renderView();
  }

  function clearMask() {
    const mask = maskRef.current;
    if (!mask) return;
    snapshot();
    const ctx = mask.getContext('2d');
    ctx.clearRect(0, 0, mask.width, mask.height);
    setDirty(false);
    renderView();
  }

  function invertMask() {
    const mask = maskRef.current;
    if (!mask) return;
    snapshot();
    const ctx = mask.getContext('2d');
    const data = ctx.getImageData(0, 0, mask.width, mask.height);
    const d = data.data;
    // 反选 = 透明度取反，颜色统一为白色
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255; d[i + 1] = 255; d[i + 2] = 255;
      d[i + 3] = 255 - d[i + 3];
    }
    ctx.putImageData(data, 0, 0);
    setDirty(true);
    renderView();
  }

  // 载入原图：长边限制到 2048，宽高对齐到 16 的倍数（VAE 下采样需要）
  useEffect(() => {
    if (!open) return undefined;
    let cancelled = false;
    let bitmap = null;
    async function load() {
      if (!source?.url) return;
      setLoading(true);
      setReady(false);
      setError('');
      undoRef.current = [];
      tintRef.current = null;
      setCanUndo(false);
      setDirty(false);
      try {
        let blob;
        try {
          blob = await (await fetch(source.url)).blob();
        } catch {
          blob = null;
        }
        if (blob) {
          bitmap = await createImageBitmap(blob);
        } else {
          bitmap = await new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error('图片读取失败'));
            img.src = source.url;
          });
        }
        if (cancelled) return;
        const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
        const width = align16(bitmap.width * scale);
        const height = align16(bitmap.height * scale);
        const base = document.createElement('canvas');
        base.width = width;
        base.height = height;
        const bctx = base.getContext('2d');
        bctx.fillStyle = '#fff'; // 透明 PNG 垫白底
        bctx.fillRect(0, 0, width, height);
        bctx.drawImage(bitmap, 0, 0, width, height);
        const mask = document.createElement('canvas');
        mask.width = width;
        mask.height = height;
        // 遮罩画布保持透明底：已涂抹处为不透明白色（导出时再垫黑底）
        mask.getContext('2d', { willReadFrequently: true });
        baseRef.current = base;
        maskRef.current = mask;
        setSize({ width, height });
        setReady(true);
      } catch (e) {
        if (!cancelled) setError(e.message || '图片读取失败');
      } finally {
        setLoading(false);
      }
    }
    load();
    return () => {
      cancelled = true;
      if (bitmap?.close) bitmap.close();
    };
  }, [open, source?.url]);

  // 显示画布跟随原图分辨率，并按容器等比缩放
  useEffect(() => {
    if (!ready) return;
    const view = viewRef.current;
    const base = baseRef.current;
    view.width = base.width;
    view.height = base.height;
    const fit = () => {
      const wrap = wrapRef.current;
      if (!wrap) return;
      const maxW = wrap.clientWidth - 32;
      const maxH = wrap.clientHeight - 32;
      const s = Math.min(maxW / base.width, maxH / base.height, 1);
      view.style.width = `${Math.max(80, Math.floor(base.width * s))}px`;
      view.style.height = `${Math.max(80, Math.floor(base.height * s))}px`;
    };
    fit();
    window.addEventListener('resize', fit);
    renderView();
    return () => window.removeEventListener('resize', fit);
  }, [ready]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  async function apply() {
    const base = baseRef.current;
    const mask = maskRef.current;
    if (!base || !mask) return;
    if (!dirty) {
      setError('请先用画笔涂出需要重新生成的区域');
      return;
    }
    const image = await canvasToBlob(base);
    // 导出黑白遮罩：透明处为黑（不重绘），涂抹处为白（重绘）
    const out = document.createElement('canvas');
    out.width = mask.width;
    out.height = mask.height;
    const octx = out.getContext('2d');
    octx.fillStyle = '#000';
    octx.fillRect(0, 0, out.width, out.height);
    octx.drawImage(mask, 0, 0);
    const m = await canvasToBlob(out);
    const stamp = Date.now();
    onApply({
      image: new File([image], `inpaint_base_${stamp}.png`, { type: 'image/png' }),
      mask: new File([m], `inpaint_mask_${stamp}.png`, { type: 'image/png' }),
      width: base.width,
      height: base.height,
      grow: Number(grow),
      name: source?.name || 'inpaint.png',
    });
  }

  if (!open) return null;

  return (
    <div className="inpaint-modal" role="dialog" aria-modal="true" aria-label="局部重绘">
      <div className="inpaint-dialog">
        <header className="inpaint-head">
          <div>
            <b>局部重绘</b>
            <span>涂抹要修改的区域，再描述这里画什么</span>
          </div>
          <button type="button" className="ghost-btn icon-only" onClick={onClose} aria-label="关闭">
            <IconClose />
          </button>
        </header>

        <div className="inpaint-body" ref={wrapRef}>
          {loading && <div className="inpaint-empty"><span className="spinner" />正在读取原图…</div>}
          {error && !ready && <div className="inpaint-empty"><IconAlert /> {error}</div>}
          {ready && (
            <div className="inpaint-stage">
              <canvas
                ref={viewRef}
                className="inpaint-canvas"
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerCancel={onPointerUp}
                onPointerLeave={onPointerUp}
              />
              <span className="inpaint-size">{size.width}×{size.height}</span>
            </div>
          )}
        </div>

        <footer className="inpaint-foot">
          <div className="inpaint-tools">
            <div className="seg">
              <button type="button" className={`seg-btn ${!erase ? 'active' : ''}`} onClick={() => setErase(false)} title="画笔：涂抹要重绘的区域">
                画笔
              </button>
              <button type="button" className={`seg-btn ${erase ? 'active' : ''}`} onClick={() => setErase(true)} title="橡皮：擦掉多涂的部分">
                橡皮
              </button>
            </div>
            <label className="inpaint-range">
              画笔
              <input type="range" min={6} max={140} value={brush} onChange={(e) => setBrush(Number(e.target.value))} />
              <span>{brush}</span>
            </label>
            <button type="button" className="ghost-btn" disabled={!canUndo} onClick={undo}><IconRetry /> 撤销</button>
            <button type="button" className="ghost-btn" disabled={!dirty} onClick={clearMask}><IconTrash /> 清除</button>
            <button type="button" className="ghost-btn" onClick={invertMask} title="只保留已涂区域、重绘其余部分（换背景常用）">反选</button>
            <label className="inpaint-grow">
              边缘扩展
              <select value={grow} onChange={(e) => setGrow(Number(e.target.value))}>
                <option value={4}>小（4）</option>
                <option value={6}>中（6）</option>
                <option value={12}>大（12）</option>
              </select>
            </label>
          </div>
          <div className="inpaint-actions">
            <span className="inpaint-hint">橙色区域会被重新生成，其余部分保持不变</span>
            {error && ready && <span className="inpaint-error"><IconAlert /> {error}</span>}
            <button type="button" className="ghost-btn" onClick={onClose}>取消</button>
            <button type="button" className="primary-btn" disabled={!ready || loading} onClick={apply}>
              <IconCheck /> 使用这张图
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}
