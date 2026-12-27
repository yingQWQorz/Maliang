// 惠大马良 - 前端 API 客户端（全部走后端代理，不直连 ComfyUI）

async function json(res) {
  const text = await res.text().catch(() => '');
  let data = {};
  try {
    data = JSON.parse(text);
  } catch {
    data = {};
  }
  if (!res.ok) {
    throw new Error(data.error || (text ? text.slice(0, 200) : `请求失败 (${res.status})`));
  }
  return data;
}

/** 健康检查 */
export async function health() {
  return json(await fetch('/api/health'));
}

/** 上传参考图，返回 ComfyUI 文件名 */
export async function uploadImage(file) {
  // 剪贴板截图 / 微信拖入的 File 常常 type 为空、name 无扩展名。
  // 规整成带扩展名的文件名，避免 ComfyUI 存成无后缀文件导致预览/加载异常。
  let name = file.name || 'pasted.png';
  if (!/\.[a-z0-9]{2,5}$/i.test(name)) name = `${name}.png`;
  const normalized = new File([file], name, { type: file.type || 'image/png' });
  const form = new FormData();
  form.append('image', normalized);
  form.append('overwrite', 'true');
  const res = await fetch('/api/upload', { method: 'POST', body: form });
  return json(res);
}

/** 可选风格 LoRA 列表 */
export async function styles() {
  return json(await fetch('/api/styles'));
}

/** 提交生成任务，返回 { prompt_id, number }。CFG 固定为 1，由后端注入。 */
export async function generate(params) {
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return json(res);
}

/** 轮询历史，取某 prompt 的结果输出 */
export async function getHistory(promptId) {
  return json(await fetch(`/api/history/${promptId}`));
}

/** 从历史里提取输出图片信息 */
export function extractOutputs(history, promptId) {
  const entry = history?.[promptId];
  if (!entry) return [];
  const outs = entry.outputs || {};
  const images = [];
  for (const nodeId of Object.keys(outs)) {
    const nodeOut = outs[nodeId];
    if (!nodeOut || !Array.isArray(nodeOut.images)) continue;
    for (const img of nodeOut.images) {
      images.push({
        filename: img.filename,
        subfolder: img.subfolder || '',
        type: img.type || 'output',
        nodeId,
      });
    }
  }
  return images;
}

/** 图片可访问 URL */
export function imageUrl(filename, subfolder = '', type = 'output') {
  const p = new URLSearchParams({ filename, subfolder, type });
  return `/api/view?${p.toString()}`;
}

/** 连接后端 WebSocket（进度事件） */
export function openProgressWs(onMessage, onOpen, onClose) {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (e) => {
    try {
      onMessage(JSON.parse(e.data));
    } catch {
      onMessage(e.data);
    }
  };
  ws.onopen = onOpen;
  ws.onclose = onClose;
  return ws;
}
