// 惠大马良 - Web 封装后端
// 只通过 ComfyUI 现有 8188 服务的只读 API 对接，不重启、不改 ComfyUI 源码。
import express from 'express';
import http from 'node:http';
import { WebSocketServer, WebSocket } from 'ws';
import path from 'node:path';
import fs from 'node:fs';
import { config } from './config.js';
import { buildPromptPayload } from './workflow.js';
import { styleList, STYLE_PRESETS } from './styles.js';

const app = express();
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true }));

const UPSTREAM = config.comfyUrl.replace(/\/$/, '');

/** 通用代理：把请求转发到 ComfyUI，回传原始响应。 */
function proxy(req, res, upstreamPath, method = req.method) {
  let targetPath = upstreamPath;
  if (!targetPath.includes('?')) {
    const q = new URL(req.url, 'http://local').search;
    if (q) targetPath += q;
  }
  const url = new URL(targetPath, UPSTREAM);
  const headers = { ...req.headers, host: url.host };
  // ComfyUI 会校验 Origin/Host 一致；代理把 Host 改成上游(8189)后，
  // 若保留浏览器的 Origin(8188) 会被判不匹配返回 403，
  // 导致参考图预览 /api/view 与结果轮询 /api/history 全部失败。
  delete headers.origin;
  delete headers.referer;
  const opts = {
    method,
    hostname: url.hostname,
    port: url.port,
    path: url.pathname + url.search,
    headers,
  };
  const proxyReq = http.request(opts, (proxyRes) => {
    res.writeHead(proxyRes.statusCode, proxyRes.headers);
    proxyRes.pipe(res);
  });
  proxyReq.on('error', (err) => {
    res.status(502).json({ error: `ComfyUI 代理失败: ${err.message}` });
  });
  if (method !== 'GET' && method !== 'HEAD') {
    proxyReq.write(req.rawBody || '');
  }
  proxyReq.end();
}

/** 为 multipart 上传捕获原始请求体（express.json 不会消费 multipart）。 */
function captureRawBody(req, res, next) {
  if (req.method !== 'POST' || !req.is('multipart/*')) return next();
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    req.rawBody = Buffer.concat(chunks);
    next();
  });
  req.on('error', next);
}

// ---- 健康检查 ----
app.get('/api/health', (req, res) => {
  http.get(`${UPSTREAM}/system_stats`, (r) => {
    let body = '';
    r.on('data', (c) => (body += c));
    r.on('end', () => res.json({ ok: true, comfy: r.statusCode, sample: body.slice(0, 200) }));
  }).on('error', (e) => res.status(502).json({ ok: false, error: e.message }));
});

// ---- 可选风格 LoRA 列表 ----
app.get('/api/styles', (req, res) => res.json(styleList()));

// ---- 节点信息（只读） ----
app.get('/api/object_info', (req, res) => proxy(req, res, '/object_info'));

// ---- 图片上传（代理到 ComfyUI /upload/image） ----
app.post('/api/upload', captureRawBody, (req, res) => proxy(req, res, '/upload/image'));

// ---- 生成：注入参数 → 提交 /prompt ----
// CFG 固定为 1；不接收负面提示词（沿用工作流模板里的默认 negative_prompt）。
// 参考图支持 image_1 .. image_5（autogrow 扁平键模型最多支持 16 张）。
app.post('/api/generate', (req, res) => {
  const body = req.body || {};
  const { text, steps, strength, resolution, width, height, seed, style, denoise, inpaint_image, inpaint_mask, inpaint_grow } = body;
  const allowedStyles = ['auto', 'none', ...STYLE_PRESETS.map((s) => s.key)];
  const params = {
    text: text ?? '',
    steps: Number(steps ?? 25),
    cfg: 1,
    style: allowedStyles.includes(style) ? style : 'auto',
    strength: strength !== undefined && strength !== '' ? Number(strength) : undefined,
    denoise: denoise !== undefined && denoise !== '' ? Number(denoise) : undefined,
    resolution: resolution !== undefined && resolution !== '' ? Number(resolution) : undefined,
    width: width !== undefined && width !== '' ? Number(width) : undefined,
    height: height !== undefined && height !== '' ? Number(height) : undefined,
    seed: seed !== undefined && seed !== '' ? Number(seed) : undefined,
    // 局部重绘：两个文件名由 /api/upload 上传后得到，存放在 ComfyUI 的 input 目录
    inpaint_image: typeof inpaint_image === 'string' ? inpaint_image : undefined,
    inpaint_mask: typeof inpaint_mask === 'string' ? inpaint_mask : undefined,
    inpaint_grow: inpaint_grow !== undefined && inpaint_grow !== '' ? Number(inpaint_grow) : undefined,
  };
  for (let i = 1; i <= 5; i += 1) {
    const v = body[`image_${i}`];
    if (v) params[`image_${i}`] = v;
  }

  let payload;
  try {
    payload = buildPromptPayload(params);
  } catch (e) {
    return res.status(500).json({ error: `工作流加载/注入失败: ${e.message}` });
  }

  const data = JSON.stringify(payload);
  const url = new URL('/prompt', UPSTREAM);
  const proxyReq = http.request(
    {
      method: 'POST',
      hostname: url.hostname,
      port: url.port,
      path: url.pathname,
      headers: {
        'content-type': 'application/json',
        'content-length': Buffer.byteLength(data),
        host: url.host,
      },
    },
    (proxyRes) => {
      let body = '';
      proxyRes.on('data', (c) => (body += c));
      proxyRes.on('end', () => {
        try {
          const parsed = JSON.parse(body);
          if (!parsed.prompt_id) {
            // ComfyUI 校验失败时仍返回 200 + node_errors / error
            const err = parsed.error
              ? (typeof parsed.error === 'string' ? parsed.error : parsed.error.message || JSON.stringify(parsed.error))
              : parsed.node_errors && Object.keys(parsed.node_errors).length
                ? `节点校验失败: ${JSON.stringify(parsed.node_errors).slice(0, 800)}`
                : 'ComfyUI 未返回 prompt_id';
            return res.status(400).json({ error: err, detail: parsed });
          }
          res.json(parsed);
        } catch {
          res.status(proxyRes.statusCode || 502).send(body);
        }
      });
    }
  );
  proxyReq.on('error', (e) => res.status(502).json({ error: `提交 /prompt 失败: ${e.message}` }));
  proxyReq.write(data);
  proxyReq.end();
});

// ---- 历史（轮询用） ----
app.get('/api/history/:id', (req, res) => proxy(req, res, `/history/${req.params.id}`));

// ---- 取图 ----
app.get('/api/view', (req, res) => proxy(req, res, '/view'));

// ---- 静态前端 ----
if (fs.existsSync(config.clientDist)) {
  // index.html 不缓存，避免用户停留在指向旧 hash 资源的页面；带 hash 的 assets 可正常缓存
  const noStoreHtml = (res, fp) => {
    if (fp.endsWith('.html')) res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
  };
  app.use(express.static(config.clientDist, { setHeaders: noStoreHtml }));
  app.get(/^\/(?!api).*/, (req, res) => {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    res.sendFile(path.join(config.clientDist, 'index.html'));
  });
} else {
  app.get('/', (req, res) =>
    res.send('前端未构建。请先在 client 目录执行 npm run build，或开发模式访问 Vite。')
  );
}

// ---- WebSocket 代理（进度事件） ----
const server = http.createServer(app);
const wss = new WebSocketServer({ server, path: '/ws' });

wss.on('connection', (clientWs) => {
  const clientId = `web-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const upstream = new WebSocket(`${UPSTREAM.replace('http', 'ws')}/ws?clientId=${clientId}`);

  upstream.on('open', () => {
    // 转发 ComfyUI → 前端
    upstream.on('message', (data) => clientWs.readyState === WebSocket.OPEN && clientWs.send(data));
    upstream.on('close', () => clientWs.close());
    upstream.on('error', () => clientWs.close());
    // 前端 → ComfyUI
    clientWs.on('message', (data) => upstream.readyState === WebSocket.OPEN && upstream.send(data));
    clientWs.on('close', () => upstream.close());
    clientWs.on('error', () => upstream.close());
  });

  upstream.on('error', (e) => {
    try { clientWs.send(JSON.stringify({ type: 'error', message: e.message })); } catch {}
    clientWs.close();
  });
});

server.listen(config.port, () => {
  console.log(`[惠大马良] Web 服务已启动: http://0.0.0.0:${config.port}`);
  console.log(`[惠大马良] 对接 ComfyUI: ${UPSTREAM}`);
  console.log(`[惠大马良] 工作流: ${config.workflowPath}`);
});
