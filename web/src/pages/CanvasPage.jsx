import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useTheme } from '../components/ThemeProvider.jsx';
import {
  getCanvasImages,
  addCanvasNode,
  updateCanvasImage,
  updateCanvasImages,
  removeCanvasImage,
  clearCanvasImages,
  getCanvasEdges,
  addCanvasEdge,
  removeCanvasEdge,
  getCanvasView,
  setCanvasView,
  subscribeCanvas,
} from '../canvasStore.js';
import * as api from '../api.js';
import {
  IconPlus, IconMinus, IconFit, IconTrash, IconUpload, IconDownload, IconBrush,
  IconCursor, IconHand, IconLink, IconMap, IconImage,
} from '../components/icons.jsx';

const MIN_SCALE = 0.05;
const MAX_SCALE = 3;
const GRID = 26;
const MAX_REFS = 5;
const MENU_W = 244;
const MENU_H = 236;

/** 把菜单屏幕坐标收进视口，避免贴边时被裁掉 */
function menuScreenPos(clientX, clientY) {
  return {
    sx: clamp(clientX, 8, Math.max(8, window.innerWidth - MENU_W - 8)),
    sy: clamp(clientY, 8, Math.max(8, window.innerHeight - MENU_H - 8)),
  };
}

const SIZES = [
  { key: '1024x1024', label: '1K · 1:1', width: 1024, height: 1024 },
  { key: '1536x1536', label: '1.5K · 1:1', width: 1536, height: 1536 },
  { key: '1280x720', label: '720p · 16:9', width: 1280, height: 720 },
  { key: '1920x1088', label: '1080p · 16:9', width: 1920, height: 1088 },
  { key: '2560x1440', label: '2K · 16:9', width: 2560, height: 1440 },
  { key: '3840x2160', label: '4K · 16:9', width: 3840, height: 2160 },
  { key: '720x1280', label: '720p · 9:16', width: 720, height: 1280 },
  { key: '1088x1920', label: '1080p · 9:16', width: 1088, height: 1920 },
  { key: '1440x2560', label: '2K · 9:16', width: 1440, height: 2560 },
  { key: '2160x3840', label: '4K · 9:16', width: 2160, height: 3840 },
  { key: '1024x768', label: '1K · 4:3', width: 1024, height: 768 },
  { key: '768x1024', label: '1K · 3:4', width: 768, height: 1024 },
];

const STYLE_FALLBACK = {
  auto: { key: 'auto', label: '自动匹配', desc: '' },
  none: { key: 'none', label: '不启用', desc: '' },
  presets: [],
};

function clamp(v, lo, hi) { return Math.min(Math.max(v, lo), hi); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** 估算节点外框（世界坐标），用于 fit / 小地图 / 框选 */
function nodeSize(node) {
  const w = node.w || 320;
  if (node.type === 'result') return { w, h: 396 + (node.images?.length ? 96 : 0) };
  const imgH = node.h && node.h > 0 ? node.h : Math.round(w * 0.72);
  return { w, h: 36 + imgH + 26 };
}

function portPos(node, side) {
  const s = nodeSize(node);
  return { x: node.x + (side === 'out' ? s.w : 0), y: node.y + s.h / 2 };
}

/** 优先用实测端口圆心（世界坐标），未测量到时退回估算值 */
function portOf(node, side, portMap) {
  return portMap?.[`${node.id}:${side}`] || portPos(node, side);
}

function edgePathScreen(from, to, view, portMap) {
  const a = portOf(from, 'out', portMap);
  const b = portOf(to, 'in', portMap);
  const ax = a.x * view.scale + view.x, ay = a.y * view.scale + view.y;
  const bx = b.x * view.scale + view.x, by = b.y * view.scale + view.y;
  const dx = Math.max(60, Math.abs(bx - ax) * 0.5);
  return `M ${ax} ${ay} C ${ax + dx} ${ay}, ${bx - dx} ${by}, ${bx} ${by}`;
}

function tempPathScreen(from, connect, view, portMap) {
  const a = portOf(from, 'out', portMap);
  const ax = a.x * view.scale + view.x, ay = a.y * view.scale + view.y;
  const bx = connect.wx * view.scale + view.x, by = connect.wy * view.scale + view.y;
  const dx = Math.max(60, Math.abs(bx - ax) * 0.5);
  return `M ${ax} ${ay} C ${ax + dx} ${ay}, ${bx - dx} ${by}, ${bx} ${by}`;
}

function truncate(s, n = 26) {
  const t = String(s || '');
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
}

export default function CanvasPage({ onUseAsRef }) {
  const wrapRef = useRef(null);
  const worldRef = useRef(null);
  const fileRef = useRef(null);
  const uploadPosRef = useRef({ wx: 160, wy: 120 });
  const linkFromRef = useRef(null);
  const { night } = useTheme();

  const [nodes, setNodes] = useState(getCanvasImages);
  const [edges, setEdges] = useState(getCanvasEdges);
  const [selectedIds, setSelectedIds] = useState([]);
  const [selectedEdgeId, setSelectedEdgeId] = useState(null);
  const [stageSize, setStageSize] = useState({ w: 900, h: 620 });
  const [view, setView] = useState(() => {
    const v = getCanvasView();
    if (v && Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.scale) && v.scale > 0) return v;
    return { x: 40, y: 40, scale: 1 };
  });
  const [tool, setTool] = useState('select');
  const [showMini, setShowMini] = useState(true);
  const [panning, setPanning] = useState(false);
  const [menu, setMenu] = useState(null);
  const [connect, setConnect] = useState(null);
  const [marquee, setMarquee] = useState(null);
  const [genState, setGenState] = useState({});
  const [styleList, setStyleList] = useState(STYLE_FALLBACK);
  const [toast, setToast] = useState('');
  const [busyRef, setBusyRef] = useState(false);
  // 实测端口圆心（世界坐标），避免用估算节点高度导致连线端点偏移
  const [portMap, setPortMap] = useState({});
  const portMapRef = useRef({});

  const viewRef = useRef(view); viewRef.current = view;
  const nodesRef = useRef(nodes); nodesRef.current = nodes;
  const edgesRef = useRef(edges); edgesRef.current = edges;
  const selectedRef = useRef(selectedIds); selectedRef.current = selectedIds;
  const toolRef = useRef(tool); toolRef.current = tool;
  const spaceRef = useRef(false);
  const panRef = useRef(null);
  const dragRef = useRef(null);
  const connectRef = useRef(null);
  const marqueeRef = useRef(null);

  useEffect(() => {
    const refresh = () => { setNodes(getCanvasImages()); setEdges(getCanvasEdges()); };
    const unsub = subscribeCanvas(refresh);
    refresh();
    return unsub;
  }, []);

  useEffect(() => {
    let alive = true;
    api.styles().then((s) => { if (alive && s?.presets) setStyleList(s); }).catch(() => {});
    return () => { alive = false; };
  }, []);

  const styleOptions = useMemo(
    () => [styleList.auto, styleList.none, ...(styleList.presets || [])].filter(Boolean),
    [styleList]
  );

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return undefined;
    const update = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      if (w > 0 && h > 0) setStageSize({ w, h });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const persistView = useCallback((v) => { setView(v); setCanvasView(v); }, []);
  const screenToWorld = useCallback((px, py) => {
    const v = viewRef.current;
    return { x: (px - v.x) / v.scale, y: (py - v.y) / v.scale };
  }, []);
  const localPos = (e) => {
    const r = wrapRef.current.getBoundingClientRect();
    return { px: e.clientX - r.left, py: e.clientY - r.top };
  };

  /**
   * 实测每个端口圆心，换算成世界坐标（相对 .wf-world 原点）。
   * 端口是 CSS `top:50%` 按节点真实高度定位的，只有实测才能与圆圈精确重合。
   */
  const measurePorts = useCallback(() => {
    const stage = wrapRef.current;
    const world = worldRef.current;
    if (!stage || !world) return;
    const sr = stage.getBoundingClientRect();
    const v = viewRef.current;
    const ox = sr.left + v.x, oy = sr.top + v.y;
    const map = {};
    world.querySelectorAll('[data-port]').forEach((el) => {
      const r = el.getBoundingClientRect();
      map[`${el.getAttribute('data-node')}:${el.getAttribute('data-port')}`] = {
        x: (r.left + r.width / 2 - ox) / v.scale,
        y: (r.top + r.height / 2 - oy) / v.scale,
      };
    });
    const old = portMapRef.current;
    const keys = new Set([...Object.keys(old), ...Object.keys(map)]);
    let changed = false;
    for (const k of keys) {
      const a = old[k], b = map[k];
      if (!a || !b || Math.abs(a.x - b.x) > 0.3 || Math.abs(a.y - b.y) > 0.3) { changed = true; break; }
    }
    if (changed) { portMapRef.current = map; setPortMap(map); }
  }, []);

  // 节点增删/拖动/内容变化（图片加载、生成结果回填）与缩放后重新实测
  useLayoutEffect(() => {
    measurePorts();
    const world = worldRef.current;
    if (!world || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(() => measurePorts());
    world.querySelectorAll('.wf-node').forEach((n) => ro.observe(n));
    return () => ro.disconnect();
  }, [nodes, view.scale, measurePorts]);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return undefined;
    const onWheel = (e) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const px = e.clientX - r.left;
      const py = e.clientY - r.top;
      const v = viewRef.current;
      const scale = clamp(v.scale * (e.deltaY > 0 ? 1 / 1.1 : 1.1), MIN_SCALE, MAX_SCALE);
      persistView({ scale, x: px - ((px - v.x) / v.scale) * scale, y: py - ((py - v.y) / v.scale) * scale });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [persistView]);

  function zoomBy(factor) {
    const v = viewRef.current;
    const scale = clamp(v.scale * factor, MIN_SCALE, MAX_SCALE);
    const cx = stageSize.w / 2, cy = stageSize.h / 2;
    persistView({ scale, x: cx - ((cx - v.x) / v.scale) * scale, y: cy - ((cy - v.y) / v.scale) * scale });
  }
  function resetView() { persistView({ x: 40, y: 40, scale: 1 }); }
  function fitView() {
    const list = nodesRef.current;
    if (!list.length) { resetView(); return; }
    const pad = 70;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    list.forEach((n) => {
      const s = nodeSize(n);
      minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + s.w); maxY = Math.max(maxY, n.y + s.h);
    });
    const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
    const scale = clamp(Math.min((stageSize.w - pad * 2) / bw, (stageSize.h - pad * 2) / bh, 1.2), MIN_SCALE, MAX_SCALE);
    persistView({ scale, x: (stageSize.w - bw * scale) / 2 - minX * scale, y: (stageSize.h - bh * scale) / 2 - minY * scale });
  }

  // 全局鼠标：拖动 / 平移 / 连线 / 框选
  useEffect(() => {
    const onMove = (e) => {
      if (dragRef.current) {
        const d = dragRef.current;
        const s = viewRef.current.scale;
        const dx = (e.clientX - d.sx) / s;
        const dy = (e.clientY - d.sy) / s;
        const patch = {};
        Object.keys(d.origins).forEach((id) => {
          patch[id] = { x: Math.round(d.origins[id].x + dx), y: Math.round(d.origins[id].y + dy) };
        });
        setNodes((prev) => prev.map((n) => (patch[n.id] ? { ...n, ...patch[n.id] } : n)));
        return;
      }
      if (panRef.current) {
        const p = panRef.current;
        setView({ scale: viewRef.current.scale, x: p.ox + (e.clientX - p.sx), y: p.oy + (e.clientY - p.sy) });
        return;
      }
      if (connectRef.current) {
        const r = wrapRef.current.getBoundingClientRect();
        const w = screenToWorld(e.clientX - r.left, e.clientY - r.top);
        connectRef.current.wx = w.x; connectRef.current.wy = w.y;
        setConnect({ ...connectRef.current });
        return;
      }
      if (marqueeRef.current) {
        const r = wrapRef.current.getBoundingClientRect();
        const w = screenToWorld(e.clientX - r.left, e.clientY - r.top);
        marqueeRef.current.x2 = w.x; marqueeRef.current.y2 = w.y;
        setMarquee({ ...marqueeRef.current });
      }
    };
    const onUp = (e) => {
      if (dragRef.current) {
        const d = dragRef.current;
        const s = viewRef.current.scale;
        const dx = (e.clientX - d.sx) / s;
        const dy = (e.clientY - d.sy) / s;
        const patch = {};
        Object.keys(d.origins).forEach((id) => {
          patch[id] = { x: Math.round(d.origins[id].x + dx), y: Math.round(d.origins[id].y + dy) };
        });
        updateCanvasImages(patch);
        dragRef.current = null;
        return;
      }
      if (panRef.current) {
        panRef.current = null;
        setPanning(false);
        setCanvasView(viewRef.current);
        return;
      }
      if (connectRef.current) {
        const fromId = connectRef.current.fromId;
        const el = document.elementFromPoint(e.clientX, e.clientY);
        const port = el?.closest?.('[data-port="in"]');
        const toId = port?.getAttribute('data-node') || null;
        if (toId && toId !== fromId) {
          addCanvasEdge(fromId, toId);
        } else if (!toId) {
          // 连线拖到空白处：弹出卡片选择，创建后自动完成连线
          const onChrome = el?.closest?.('.canvas-float-tools, .canvas-zoom, .canvas-minimap, .canvas-selection-bar, .canvas-topbar');
          if (!onChrome) {
            const r = wrapRef.current.getBoundingClientRect();
            const w = screenToWorld(e.clientX - r.left, e.clientY - r.top);
            const sp = menuScreenPos(e.clientX, e.clientY);
            setMenu({ ...sp, wx: w.x, wy: w.y, mode: 'connect', fromId });
          }
        }
        connectRef.current = null;
        setConnect(null);
        return;
      }
      if (marqueeRef.current) {
        const m = marqueeRef.current;
        const x1 = Math.min(m.x1, m.x2), x2 = Math.max(m.x1, m.x2);
        const y1 = Math.min(m.y1, m.y2), y2 = Math.max(m.y1, m.y2);
        const hits = nodesRef.current.filter((n) => {
          const sz = nodeSize(n);
          return n.x < x2 && n.x + sz.w > x1 && n.y < y2 && n.y + sz.h > y1;
        }).map((n) => n.id);
        setSelectedIds(hits);
        marqueeRef.current = null;
        setMarquee(null);
      }
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); };
  }, [screenToWorld]);

  useEffect(() => {
    const down = (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      const typing = ['input', 'textarea', 'select'].includes(tag) || e.target?.isContentEditable;
      if (e.code === 'Space' && !typing) { spaceRef.current = true; e.preventDefault(); }
      if (typing) return;
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        if (selectedEdgeId) { removeCanvasEdge(selectedEdgeId); setSelectedEdgeId(null); }
        else if (selectedRef.current.length) {
          selectedRef.current.forEach((id) => removeCanvasImage(id));
          setSelectedIds([]);
        }
      } else if (e.key === 'Escape') {
        setSelectedIds([]); setSelectedEdgeId(null); setMenu(null);
        marqueeRef.current = null; setMarquee(null);
        connectRef.current = null; setConnect(null);
      }
    };
    const up = (e) => { if (e.code === 'Space') spaceRef.current = false; };
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); };
  }, [selectedEdgeId]);

  function handleWrapMouseDown(e) {
    if (e.button === 2) return;
    setMenu(null);
    if (e.target.closest?.('.wf-node, .wf-port, .wf-edge')) return;
    if (e.button === 1 || spaceRef.current || toolRef.current === 'pan') {
      panRef.current = { sx: e.clientX, sy: e.clientY, ox: viewRef.current.x, oy: viewRef.current.y };
      setPanning(true); setSelectedIds([]); setSelectedEdgeId(null);
      return;
    }
    if (e.shiftKey) {
      const { px, py } = localPos(e);
      const w = screenToWorld(px, py);
      marqueeRef.current = { x1: w.x, y1: w.y, x2: w.x, y2: w.y };
      setMarquee({ ...marqueeRef.current });
      setSelectedIds([]); setSelectedEdgeId(null);
      return;
    }
    panRef.current = { sx: e.clientX, sy: e.clientY, ox: viewRef.current.x, oy: viewRef.current.y };
    setPanning(true); setSelectedIds([]); setSelectedEdgeId(null);
  }

  function handleContextMenu(e) {
    e.preventDefault();
    // 节点上右键也允许新建卡片（落在节点右侧，避免重叠）
    const { px, py } = localPos(e);
    const w = screenToWorld(px, py);
    const sp = menuScreenPos(e.clientX, e.clientY);
    setMenu({ ...sp, wx: w.x, wy: w.y, mode: 'blank', fromId: null });
  }

  function startNodeDrag(e, node) {
    if (e.button !== 0 || toolRef.current === 'pan' || spaceRef.current) return;
    e.stopPropagation();
    const ids = selectedRef.current.includes(node.id) ? selectedRef.current : [node.id];
    if (!selectedRef.current.includes(node.id)) setSelectedIds([node.id]);
    const origins = {};
    nodesRef.current.forEach((n) => { if (ids.includes(n.id)) origins[n.id] = { x: n.x, y: n.y }; });
    dragRef.current = { sx: e.clientX, sy: e.clientY, origins };
    setSelectedEdgeId(null);
  }

  function startConnect(e, node) {
    e.stopPropagation();
    e.preventDefault();
    const p = portOf(node, 'out', portMapRef.current);
    connectRef.current = { fromId: node.id, wx: p.x, wy: p.y };
    setConnect({ ...connectRef.current });
  }

  function createResult() {
    if (!menu) return;
    const list = addCanvasNode({
      type: 'result', prompt: '', style: 'auto', sizeKey: '1024x1024', steps: 25, images: [],
      x: Math.round(menu.wx - 40), y: Math.round(menu.wy - 40),
    });
    const created = list[list.length - 1];
    if (menu.mode === 'connect' && menu.fromId && created) {
      addCanvasEdge(menu.fromId, created.id);
      setSelectedIds([created.id]);
    }
    setMenu(null);
  }

  async function uploadImageCards(files, pos, linkFrom) {
    const list = Array.from(files || []).filter(Boolean);
    if (!list.length) return;
    const base = pos || { wx: 160, wy: 120 };
    for (let i = 0; i < list.length; i += 1) {
      try {
        const up = await api.uploadImage(list[i]);
        if (!up?.name) throw new Error('上传失败');
        const added = addCanvasNode({
          type: 'image', name: up.name,
          url: api.imageUrl(up.name, up.subfolder || '', 'input'),
          inputName: up.name,
          x: Math.round(base.wx + (i % 3) * 360),
          y: Math.round(base.wy + Math.floor(i / 3) * 300),
          w: 320, h: 0,
        });
        if (linkFrom) {
          const created = added[added.length - 1];
          if (created) addCanvasEdge(linkFrom, created.id);
        }
      } catch (err) {
        setToast(`上传图片失败：${err.message || err}`);
      }
    }
  }

  function patchNode(id, patch) { updateCanvasImage(id, patch); }

  async function ensureInputName(node) {
    if (node.inputName) return node.inputName;
    if (!node.url) return null;
    const res = await fetch(node.url);
    const blob = await res.blob();
    const name = `${(node.name || 'reference').replace(/\.[a-z0-9]+$/i, '')}.png`;
    const up = await api.uploadImage(new File([blob], name, { type: blob.type || 'image/png' }));
    if (!up?.name) throw new Error('参考图上传失败');
    patchNode(node.id, { inputName: up.name });
    return up.name;
  }

  async function runGenerate(node) {
    if (genState[node.id]?.status === 'running') return;
    if (!node.prompt?.trim()) { setToast('请先填写提示词'); return; }
    setGenState((s) => ({ ...s, [node.id]: { status: 'running', error: '', tick: 0 } }));
    const timer = setInterval(() => {
      setGenState((s) => (s[node.id]?.status === 'running'
        ? { ...s, [node.id]: { ...s[node.id], tick: (s[node.id].tick || 0) + 1 } } : s));
    }, 1000);
    try {
      const incoming = edgesRef.current
        .filter((e) => e.to === node.id)
        .map((e) => nodesRef.current.find((n) => n.id === e.from))
        .filter(Boolean).slice(0, MAX_REFS);
      const images = {};
      for (let i = 0; i < incoming.length; i += 1) {
        const nm = await ensureInputName(incoming[i]);
        if (nm) images[`image_${i + 1}`] = nm;
      }
      const size = SIZES.find((s) => s.key === node.sizeKey) || SIZES[0];
      const { prompt_id } = await api.generate({
        text: node.prompt.trim(),
        steps: Number(node.steps) || 25,
        style: node.style || 'auto',
        width: size.width, height: size.height,
        ...images,
      });
      let outputs = [];
      for (let i = 0; i < 1800; i += 1) {
        await sleep(2000);
        const history = await api.getHistory(prompt_id);
        outputs = api.extractOutputs(history, prompt_id);
        if (outputs.length) break;
      }
      if (!outputs.length) throw new Error('等待超时，未获取到图片');
      patchNode(node.id, {
        images: outputs.map((o) => ({ name: o.filename, url: api.imageUrl(o.filename, o.subfolder, o.type) })),
        promptId: prompt_id,
      });
      setGenState((s) => ({ ...s, [node.id]: { status: 'done', error: '', tick: s[node.id]?.tick || 0 } }));
    } catch (err) {
      setGenState((s) => ({ ...s, [node.id]: { status: 'error', error: err.message || String(err), tick: 0 } }));
    } finally {
      clearInterval(timer);
    }
  }

  async function useResultAsRef(img, node) {
    if (!onUseAsRef || busyRef) return;
    setBusyRef(true);
    try {
      const nm = await ensureInputName({ id: node.id, url: img.url, name: img.name, inputName: node.inputName });
      onUseAsRef({ name: nm, url: api.imageUrl(nm, '', 'input') });
    } catch (err) {
      setToast(`作为参考图失败：${err.message || err}`);
    } finally {
      setBusyRef(false);
    }
  }

  function handleRemove(id) {
    removeCanvasImage(id);
    setSelectedIds((ids) => ids.filter((x) => x !== id));
  }
  function handleClear() {
    if (!window.confirm('确定要清空画布上的全部卡片和连线吗？')) return;
    clearCanvasImages();
    setSelectedIds([]); setSelectedEdgeId(null);
  }

  const mini = useMemo(() => {
    if (!showMini) return null;
    const vw = stageSize.w / view.scale, vh = stageSize.h / view.scale;
    const vx = -view.x / view.scale, vy = -view.y / view.scale;
    let minX = Math.min(vx, 0), minY = Math.min(vy, 0);
    let maxX = Math.max(vx + vw, stageSize.w), maxY = Math.max(vy + vh, stageSize.h);
    nodes.forEach((n) => {
      const s = nodeSize(n);
      minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + s.w); maxY = Math.max(maxY, n.y + s.h);
    });
    const pad = 80;
    minX -= pad; minY -= pad; maxX += pad; maxY += pad;
    const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
    const MW = 200, MH = 130;
    const s = Math.min(MW / bw, MH / bh);
    const ox = (MW - bw * s) / 2, oy = (MH - bh * s) / 2;
    return {
      MW, MH, ox, oy, minX, s,
      nodes: nodes.map((n) => {
        const sz = nodeSize(n);
        return { id: n.id, x: ox + (n.x - minX) * s, y: oy + (n.y - minY) * s, w: Math.max(3, sz.w * s), h: Math.max(3, sz.h * s), type: n.type };
      }),
      viewport: { x: ox + (vx - minX) * s, y: oy + (vy - minY) * s, w: vw * s, h: vh * s },
    };
  }, [showMini, nodes, view, stageSize]);

  function jumpMini(e) {
    if (!mini) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = clamp((e.clientX - rect.left) / rect.width, 0, 1) * mini.MW;
    const py = clamp((e.clientY - rect.top) / rect.height, 0, 1) * mini.MH;
    const wx = mini.minX + (px - mini.ox) / mini.s;
    const wy = mini.minY + (py - mini.oy) / mini.s;
    persistView({ scale: view.scale, x: stageSize.w / 2 - wx * view.scale, y: stageSize.h / 2 - wy * view.scale });
  }

  const nodeById = useMemo(() => Object.fromEntries(nodes.map((n) => [n.id, n])), [nodes]);
  const selectedCount = selectedIds.length;
  const cursor = panning || tool === 'pan' ? 'grabbing' : (tool === 'pan' ? 'grab' : 'default');
  const dotStyle = {
    backgroundImage: `radial-gradient(circle, ${night ? '#26333f' : '#dbe5df'} 1.15px, transparent 1.2px)`,
    backgroundSize: `${GRID * view.scale}px ${GRID * view.scale}px`,
    backgroundPosition: `${view.x}px ${view.y}px`,
  };

  return (
    <div className="canvas-page">
      <div className="canvas-topbar">
        <div className="canvas-brand">
          <span className="canvas-brand-mark"><IconLink /></span>
          <span className="canvas-title">工作流画布</span>
          {nodes.length > 0 && <span className="canvas-count">{nodes.length} 卡片 · {edges.length} 连线</span>}
        </div>
        <div className="canvas-top-actions">
          <span className="canvas-tip">右键空白处新建卡片 · 拖端口连线，松手在空白处可创建并自动连接 · Shift 框选 · 空格平移</span>
          <label className="tool-btn primary" title="上传图片卡片">
            <IconUpload /> 上传图片
            <input type="file" accept="image/*" multiple hidden onChange={(e) => {
              const f = Array.from(e.target.files || []); e.target.value = '';
              if (!f.length) return;
              const w = screenToWorld(stageSize.w / 2, stageSize.h / 3);
              uploadImageCards(f, w);
            }} />
          </label>
        </div>
      </div>

      <div className={`wf-stage ${tool === 'pan' ? 'is-pan' : ''}`} ref={wrapRef}
        style={{ ...dotStyle, cursor }}
        onMouseDown={handleWrapMouseDown}
        onContextMenu={handleContextMenu}
      >
        <svg className="wf-edges" width={stageSize.w} height={stageSize.h}>
          {edges.map((edge) => {
            const from = nodeById[edge.from];
            const to = nodeById[edge.to];
            if (!from || !to) return null;
            const sel = selectedEdgeId === edge.id;
            const d = edgePathScreen(from, to, view, portMap);
            return (
              <g key={edge.id}>
                <path className="wf-edge-line" d={d} fill="none"
                  stroke={sel ? '#61d58a' : (night ? '#4a6072' : '#9db3a5')} strokeWidth={sel ? 3 : 2} strokeLinecap="round" />
                <path className="wf-edge-hit" d={d} fill="none" stroke="transparent" strokeWidth={16}
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={(e) => { e.stopPropagation(); setSelectedEdgeId(edge.id); setSelectedIds([]); }} />
              </g>
            );
          })}
          {connect && nodeById[connect.fromId] && (
            <path className="wf-edge-temp" d={tempPathScreen(nodeById[connect.fromId], connect, view, portMap)}
              fill="none" stroke="#61d58a" strokeWidth={2} strokeDasharray="7 5" strokeLinecap="round" />
          )}
        </svg>

        <div className="wf-world" ref={worldRef} style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
          {nodes.map((node, idx) => {
            const sel = selectedIds.includes(node.id);
            const isResult = node.type === 'result';
            return (
              <div key={node.id} data-node={node.id}
                className={`wf-node ${isResult ? 'wf-result' : 'wf-image'} ${sel ? 'is-selected' : ''}`}
                style={{ left: node.x, top: node.y, width: node.w || 320, zIndex: sel ? 8 : 3 }}
                onMouseDown={(e) => {
                  if (e.target.closest('button,input,textarea,select,.wf-port')) return;
                  startNodeDrag(e, node);
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  setSelectedIds(e.shiftKey
                    ? (selectedIds.includes(node.id) ? selectedIds.filter((x) => x !== node.id) : [...selectedIds, node.id])
                    : [node.id]);
                  setSelectedEdgeId(null);
                }}
              >
                <div className="wf-port wf-port-in" data-port="in" data-node={node.id} title="输入端口">
                  <span className="wf-port-dot" />
                </div>

                <div className="wf-node-head">
                  <span className={`wf-type ${isResult ? 'result' : 'image'}`}>
                    {isResult ? <IconLink /> : <IconImage />}
                  </span>
                  <b title={node.name || '结果卡片'}>{isResult ? '结果卡片' : truncate(node.name)}</b>
                  <span className="wf-index">#{String(idx + 1).padStart(2, '0')}</span>
                  <span className="wf-head-spacer" />
                  <button className="wf-icon-btn" title="删除卡片" onMouseDown={(e) => e.stopPropagation()} onClick={(e) => { e.stopPropagation(); handleRemove(node.id); }}><IconTrash /></button>
                </div>

                {isResult ? (
                  <div className="wf-result-body">
                    <label className="wf-field">
                      <span>提示词</span>
                      <textarea value={node.prompt || ''} rows={3} placeholder="描述你想生成的画面…"
                        onMouseDown={(e) => e.stopPropagation()}
                        onChange={(e) => patchNode(node.id, { prompt: e.target.value })} />
                    </label>
                    <div className="wf-field-row">
                      <label className="wf-field">
                        <span>风格 / LoRA</span>
                        <select value={node.style || 'auto'} onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => patchNode(node.id, { style: e.target.value })}>
                          {styleOptions.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                        </select>
                      </label>
                      <label className="wf-field wf-field-sm">
                        <span>尺寸</span>
                        <select value={node.sizeKey || '1024x1024'} onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => patchNode(node.id, { sizeKey: e.target.value })}>
                          {SIZES.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                        </select>
                      </label>
                    </div>
                    <label className="wf-field">
                      <span>步数 <b className="wf-steps-num">{node.steps || 25}</b></span>
                      <input type="range" min={10} max={40} step={1} value={node.steps || 25}
                        onMouseDown={(e) => e.stopPropagation()}
                        onChange={(e) => patchNode(node.id, { steps: Number(e.target.value) })} />
                    </label>
                    <button className="wf-generate" disabled={genState[node.id]?.status === 'running'}
                      onMouseDown={(e) => e.stopPropagation()}
                      onClick={(e) => { e.stopPropagation(); runGenerate(node); }}>
                      {genState[node.id]?.status === 'running' ? `生成中… ${genState[node.id].tick}s` : '生成图片'}
                    </button>
                    {genState[node.id]?.status === 'error' && (
                      <div className="wf-error" title={genState[node.id].error}>{genState[node.id].error}</div>
                    )}
                    {!!node.images?.length && (
                      <div className="wf-results">
                        {node.images.map((img) => (
                          <div className="wf-result-img" key={img.name}>
                            <img src={img.url} alt={img.name} draggable={false} />
                            <div className="wf-result-actions">
                              <a className="wf-mini-btn" href={img.url} download={img.name} title="下载" onMouseDown={(e) => e.stopPropagation()}><IconDownload /></a>
                              <button className="wf-mini-btn" title="作为参考图" disabled={busyRef}
                                onMouseDown={(e) => e.stopPropagation()}
                                onClick={(e) => { e.stopPropagation(); useResultAsRef(img, node); }}><IconBrush /></button>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  <>
                    <div className="wf-image-body">
                      {node.url ? <img src={node.url} alt={node.name} draggable={false} /> : <div className="wf-noimg">无预览</div>}
                    </div>
                    <div className="wf-node-foot">
                      <span>{node.inputName ? '已就绪 · 参考图' : '图片卡片'}</span>
                      <span className="wf-badge">参考图</span>
                    </div>
                  </>
                )}

                <div className="wf-port wf-port-out" data-port="out" data-node={node.id}
                  title={isResult ? '输出端口（生成后的图可作参考）' : '输出端口（拖到结果卡片作为参考）'}
                  onMouseDown={(e) => startConnect(e, node)}>
                  <span className="wf-port-dot" />
                </div>
              </div>
            );
          })}

          {marquee && (
            <div className="wf-marquee" style={{
              left: Math.min(marquee.x1, marquee.x2),
              top: Math.min(marquee.y1, marquee.y2),
              width: Math.abs(marquee.x2 - marquee.x1),
              height: Math.abs(marquee.y2 - marquee.y1),
            }} />
          )}
        </div>

        <div className="canvas-float-tools">
          <button className={`float-tool ${tool === 'select' ? 'active' : ''}`} onClick={() => setTool('select')} title="选择工具"><IconCursor /></button>
          <button className={`float-tool ${tool === 'pan' ? 'active' : ''}`} onClick={() => setTool('pan')} title="平移工具"><IconHand /></button>
          <span className="float-sep" />
          <button className="float-tool" onClick={fitView} title="适应画布"><IconFit /></button>
          <button className="float-tool zoom-text" onClick={resetView} title="恢复 100%">{Math.round(view.scale * 100)}%</button>
          <span className="float-sep" />
          <button className={`float-tool ${showMini ? 'active' : ''}`} onClick={() => setShowMini((v) => !v)} title="小地图"><IconMap /></button>
          <button className="float-tool danger" onClick={handleClear} disabled={!nodes.length} title="清空画布"><IconTrash /></button>
        </div>

        <div className="canvas-zoom">
          <button onClick={() => zoomBy(1 / 1.2)} title="缩小"><IconMinus /></button>
          <button onClick={() => zoomBy(1.2)} title="放大"><IconPlus /></button>
        </div>

        {mini && nodes.length > 0 && (
          <div className="canvas-minimap" title="点击跳转视口">
            <svg width={mini.MW} height={mini.MH} onClick={jumpMini}>
              {mini.nodes.map((n) => <rect key={n.id} x={n.x} y={n.y} width={n.w} height={n.h} rx={2} fill={n.type === 'result' ? '#61d58a' : '#7f93a4'} opacity={0.6} />)}
              <rect x={mini.viewport.x} y={mini.viewport.y} width={mini.viewport.w} height={mini.viewport.h}
                fill="rgba(97,213,138,0.10)" stroke="#61d58a" strokeWidth={1.5} rx={2} />
            </svg>
            <span className="minimap-label">导航地图</span>
          </div>
        )}

        {!nodes.length && (
          <div className="canvas-empty">
            <span className="canvas-empty-icon"><IconLink /></span>
            <b>搭建你的生图工作流</b>
            <span>在空白处<b>右键</b>，创建「上传图片卡片」作为参考图，创建「结果卡片」写提示词、选风格步数；把参考图右侧圆点拖到结果卡片左侧圆点连线，或直接拖到空白处快速创建并连接，点「生成图片」即可。</span>
          </div>
        )}

        {selectedCount === 1 && (
          <div className="canvas-selection-bar">
            <span className="canvas-sel-name">{nodeById[selectedIds[0]]?.name || '结果卡片'}</span>
            <button className="ghost-btn" onClick={() => { const n = nodeById[selectedIds[0]]; if (n?.type === 'image' && n.url) { const a = document.createElement('a'); a.href = n.url; a.download = n.name || 'image.png'; a.click(); } }}><IconDownload /> 下载</button>
            <button className="ghost-btn danger" onClick={() => handleRemove(selectedIds[0])}><IconTrash /> 删除</button>
          </div>
        )}
        {selectedCount > 1 && (
          <div className="canvas-selection-bar">
            <span className="canvas-sel-name">已选中 {selectedCount} 张卡片</span>
            <button className="ghost-btn danger" onClick={() => { selectedIds.forEach((id) => removeCanvasImage(id)); setSelectedIds([]); }}><IconTrash /> 删除全部</button>
          </div>
        )}

        {menu && createPortal(
          <>
            <div className="wf-menu-mask" onMouseDown={() => setMenu(null)} onContextMenu={(e) => { e.preventDefault(); setMenu(null); }} />
            <div className={`wf-context-menu ${menu.mode === 'connect' ? 'is-connect' : ''}`}
              style={{ left: menu.sx, top: menu.sy }} onMouseDown={(e) => e.stopPropagation()}>
              <div className="wf-menu-title">
                {menu.mode === 'connect' ? '连线到空白处 · 创建并连接' : '新建卡片'}
              </div>
              <button className="is-recommend" onClick={createResult}>
                <span className="wf-menu-ico result"><IconLink /></span>
                <span><b>新建结果卡片</b><small>{menu.mode === 'connect' ? '创建并自动连上这条线' : '写提示词、选风格步数并生成'}</small></span>
              </button>
              <button onClick={() => {
                uploadPosRef.current = { wx: menu.wx, wy: menu.wy };
                linkFromRef.current = menu.mode === 'connect' ? menu.fromId : null;
                setMenu(null);
                fileRef.current?.click();
              }}>
                <span className="wf-menu-ico image"><IconUpload /></span>
                <span><b>上传图片卡片</b><small>{menu.mode === 'connect' ? '创建图片卡片并自动连接' : '作为参考图连到结果卡片'}</small></span>
              </button>
              <span className="wf-menu-sep" />
              {menu.mode === 'blank' ? (
                <button onClick={() => { setMenu(null); fitView(); }}>
                  <span className="wf-menu-ico"><IconFit /></span>
                  <span><b>适应画布</b></span>
                </button>
              ) : (
                <button onClick={() => { linkFromRef.current = null; setMenu(null); }}>
                  <span className="wf-menu-ico"><IconMinus /></span>
                  <span><b>取消连线</b></span>
                </button>
              )}
            </div>
          </>, document.body
        )}
        <input ref={fileRef} type="file" accept="image/*" multiple hidden
          onChange={(e) => {
            const f = Array.from(e.target.files || []); e.target.value = '';
            if (f.length) uploadImageCards(f, uploadPosRef.current, linkFromRef.current);
            linkFromRef.current = null;
          }} />

        {toast && <div className="canvas-toast"><span>{toast}</span><button type="button" onClick={() => setToast('')}>知道了</button></div>}
      </div>
    </div>
  );
}
