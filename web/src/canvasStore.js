// 画布节点 + 连线 + 视口的轻量持久化存储（localStorage 桥接聊天页与画布页）
const KEY = 'hdml-canvas-images';
const EDGE_KEY = 'hdml-canvas-edges';
const VIEW_KEY = 'hdml-canvas-view';
const EVENT = 'hdml-canvas-changed';

function emit() {
  try {
    window.dispatchEvent(new CustomEvent(EVENT));
  } catch {
    /* SSR/测试环境忽略 */
  }
}

function readArray(key) {
  try {
    const v = JSON.parse(localStorage.getItem(key) || '[]');
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

export function getCanvasImages() {
  return readArray(KEY);
}

function save(list) {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {
    /* localStorage 满时忽略 */
  }
  emit();
  return list;
}

export function addCanvasImage(img) {
  const list = getCanvasImages();
  // 按 url 去重
  if (list.some((x) => x.url === img.url)) {
    emit();
    return list;
  }
  const n = list.length;
  const entry = {
    ...img,
    id: img.id || `img-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    x: img.x ?? 80 + (n % 4) * 380,
    y: img.y ?? 80 + Math.floor(n / 4) * 330,
    w: img.w ?? 320,
    h: img.h ?? 0,
  };
  list.push(entry);
  return save(list);
}

/** 通用节点创建（不做 url 去重，供结果卡片等无 url 节点使用） */
export function addCanvasNode(node) {
  const list = getCanvasImages();
  const entry = {
    w: 320, h: 0,
    ...node,
    id: node.id || `node-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    x: node.x ?? 120,
    y: node.y ?? 120,
  };
  list.push(entry);
  return save(list);
}

export function updateCanvasImage(id, patch) {
  return updateCanvasImages({ [id]: patch });
}

export function updateCanvasImages(patches) {
  // patches: { [id]: {x,y,w,h,...} } —— 批量更新，用于多节点拖动结束一次性落盘
  if (!patches || !Object.keys(patches).length) return getCanvasImages();
  const list = getCanvasImages().map((x) => (patches[x.id] ? { ...x, ...patches[x.id] } : x));
  return save(list);
}

export function removeCanvasImage(id) {
  const list = getCanvasImages().filter((x) => x.id !== id);
  save(list);
  removeEdgesForNode(id); // 级联删除与该节点相连的连线
  return list;
}

export function clearCanvasImages() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
  try {
    localStorage.removeItem(EDGE_KEY);
  } catch {
    /* ignore */
  }
  emit();
  return [];
}

// ---------------- 连线（工作流节点关系）----------------

export function getCanvasEdges() {
  return readArray(EDGE_KEY);
}

function saveEdges(list) {
  try {
    localStorage.setItem(EDGE_KEY, JSON.stringify(list));
  } catch {
    /* ignore */
  }
  emit();
  return list;
}

/** 新增连线：from 节点输出端口 -> to 节点输入端口。去重、禁止自环。 */
export function addCanvasEdge(from, to) {
  if (!from || !to || from === to) return getCanvasEdges();
  const list = getCanvasEdges();
  if (list.some((e) => e.from === from && e.to === to)) return list;
  const edge = {
    id: `edge-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    from,
    to,
  };
  list.push(edge);
  return saveEdges(list);
}

export function removeCanvasEdge(id) {
  return saveEdges(getCanvasEdges().filter((e) => e.id !== id));
}

export function removeEdgesForNode(nodeId) {
  const list = getCanvasEdges().filter((e) => e.from !== nodeId && e.to !== nodeId);
  return saveEdges(list);
}

export function clearCanvasEdges() {
  try {
    localStorage.removeItem(EDGE_KEY);
  } catch {
    /* ignore */
  }
  emit();
  return [];
}

// ---------------- 视口 ----------------

export function getCanvasView() {
  try {
    return JSON.parse(localStorage.getItem(VIEW_KEY) || 'null');
  } catch {
    return null;
  }
}

export function setCanvasView(view) {
  try {
    localStorage.setItem(VIEW_KEY, JSON.stringify(view));
  } catch {
    /* ignore */
  }
}

/** 订阅画布数据变化（聊天页「放到画布」/ 其他标签页 / 本地拖拽更新）。返回取消函数。 */
export function subscribeCanvas(fn) {
  window.addEventListener(EVENT, fn);
  window.addEventListener('storage', fn);
  return () => {
    window.removeEventListener(EVENT, fn);
    window.removeEventListener('storage', fn);
  };
}
