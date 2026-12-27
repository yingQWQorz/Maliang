const { app, BrowserWindow, Notification, ipcMain, Tray, Menu, shell, nativeImage } = require('electron');
const path = require('path');
const fs = require('fs');
const http = require('http');
const https = require('https');

// 与后台监控一致关闭 GPU 合成，避免部分 Windows 环境下 Electron 白屏。
app.disableHardwareAcceleration();

// 默认走校园网内服务器地址（发给其他人用，他们无需 Termius 映射，直连内网 IP 即可）。
// 若自己在本机用 Termius/端口映射访问，可在托盘菜单或网页侧栏「软件设置」里改成 http://127.0.0.1:8188/ ，配置持久化。
const DEFAULT_URL = 'http://10.50.193.12:8188/';
const LOCAL_URL = 'http://127.0.0.1:8188/';
const CONFIG_PATH = path.join(app.getPath('userData'), 'app-config.json');

function normalizeUrl(raw) {
  let u = (raw || '').trim();
  if (!u) return DEFAULT_URL;
  if (!/^https?:\/\//i.test(u)) u = 'http://' + u;
  if (!u.endsWith('/')) u += '/';
  return u;
}

function loadUrl() {
  try {
    const cfg = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
    if (cfg.serverUrl && /^https?:\/\//i.test(cfg.serverUrl)) return normalizeUrl(cfg.serverUrl);
  } catch (e) {}
  return DEFAULT_URL;
}
function saveUrl(url) {
  try { fs.writeFileSync(CONFIG_PATH, JSON.stringify({ serverUrl: url })); } catch (e) {}
}

function candidateUrls() {
  const preferred = loadUrl();
  const other = preferred === LOCAL_URL ? DEFAULT_URL : LOCAL_URL;
  return [preferred, other].filter((v, i, a) => a.indexOf(v) === i);
}

// 轻量探测：只要服务已监听并返回 HTTP 响应就算就绪，不等整页渲染。
function probeUrl(url, timeoutMs = 1200) {
  return new Promise((resolve) => {
    try {
      const u = new URL(url);
      const mod = u.protocol === 'https:' ? https : http;
      const req = mod.get({
        hostname: u.hostname,
        port: u.port || (u.protocol === 'https:' ? 443 : 80),
        path: '/api/health',
        timeout: timeoutMs,
      }, (res) => { res.resume(); resolve(res.statusCode >= 200 && res.statusCode < 500); });
      req.on('timeout', () => { req.destroy(); resolve(false); });
      req.on('error', () => resolve(false));
    } catch (e) { resolve(false); }
  });
}

async function pickReachableUrl(waitMs = 45000) {
  const candidates = candidateUrls();
  const deadline = Date.now() + waitMs;
  while (true) {
    for (const u of candidates) {
      if (await probeUrl(u)) return u;
    }
    if (Date.now() >= deadline) return null;
    await new Promise((r) => setTimeout(r, 1500));
  }
}

let mainWindow = null;
let tray = null;
let isQuitting = false;
let currentUrl = loadUrl();
let reconnectTimer = null;

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

function showHtml(html) {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  mainWindow.loadURL('data:text/html;charset=utf-8,' + encodeURIComponent(html));
}

function buildNoticeHtml(kind, url, detail) {
  const connecting = kind === 'loading';
  const title = connecting ? '正在连接生图服务…' : '暂时连不上生图服务';
  const desc = connecting
    ? '正在等待服务器 / 本机端口映射就绪，请稍候，就绪后会自动打开。'
    : '目标地址没有响应。若使用 Termius 端口映射，请先确认隧道已连接；或在校园网内改用内网地址。';
  return `<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>${title}</title>
<style>body{font-family:"Microsoft YaHei",system-ui,sans-serif;background:#f5f6f8;color:#222;display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
.c{background:#fff;padding:32px;border-radius:14px;box-shadow:0 6px 24px rgba(0,0,0,.08);width:480px;text-align:center}
h2{margin:0 0 10px;font-size:19px}p{color:#666;font-size:13px;line-height:1.7;margin:0 0 14px}
code{background:#eef2ff;color:#4338ca;padding:3px 8px;border-radius:6px;font-size:12px}
.small{font-size:12px;color:#999;word-break:break-all}
.row{display:flex;gap:10px;margin-top:20px}button{flex:1;padding:10px;border:0;border-radius:8px;font-size:14px;cursor:pointer}
.primary{background:#4f46e5;color:#fff}.ghost{background:#eee;color:#333}
.spin{width:26px;height:26px;margin:0 auto 16px;border:3px solid #e0e7ff;border-top-color:#4f46e5;border-radius:50%;animation:r .8s linear infinite}
@keyframes r{to{transform:rotate(360deg)}}</style></head><body>
<div class="c">${connecting ? '<div class="spin"></div>' : ''}<h2>${title}</h2><p>${desc}</p>
<p>目标地址：<code>${String(url).replace(/</g, '&lt;')}</code></p>
${detail ? `<p class="small">${String(detail).replace(/</g, '&lt;').slice(0, 160)}</p>` : ''}
${connecting ? '' : '<div class="row"><button class="ghost" id="cfg">设置服务器地址</button><button class="primary" id="retry">立即重试</button></div>'}
</div>
<script>
const cfg=document.getElementById('cfg'), retry=document.getElementById('retry');
if(cfg) cfg.onclick=()=>window.desktopAPI.openServerSettings();
if(retry) retry.onclick=()=>window.desktopAPI.retryServer();
<\/script></body></html>`;
}

function stopReconnect() {
  if (reconnectTimer) { clearInterval(reconnectTimer); reconnectTimer = null; }
}
function startReconnect() {
  if (reconnectTimer) return;
  reconnectTimer = setInterval(async () => {
    if (!mainWindow || mainWindow.isDestroyed()) return stopReconnect();
    const u = await pickReachableUrl(0);
    if (u) { stopReconnect(); loadPage(u); }
  }, 5000);
}
function showErrorPage(url, detail) {
  showHtml(buildNoticeHtml('error', url || currentUrl, detail));
  startReconnect();
}

function loadPage(url) {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  currentUrl = normalizeUrl(url);
  mainWindow.loadURL(currentUrl).catch((err) => showErrorPage(currentUrl, err && err.message));
}

function navigate(url) {
  url = normalizeUrl(url);
  saveUrl(url);
  refreshTray();
  loadPage(url);
}

function askServerUrl() {
  showHtml(buildSettingsHtml(loadUrl()));
}

function buildSettingsHtml(current) {
  return `<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>设置服务器地址</title>
<style>body{font-family:"Microsoft YaHei",system-ui,sans-serif;background:#f5f6f8;color:#222;display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
.c{background:#fff;padding:28px;border-radius:14px;box-shadow:0 6px 24px rgba(0,0,0,.1);width:440px}
h2{margin:0 0 8px;font-size:18px}p{color:#666;font-size:13px;line-height:1.6;margin:0 0 18px}
input{width:100%;box-sizing:border-box;padding:11px 12px;font-size:14px;border:1px solid #ccc;border-radius:8px}
.row{display:flex;gap:10px;margin-top:18px}button{flex:1;padding:11px;border:0;border-radius:8px;font-size:14px;cursor:pointer}
.primary{background:#4f46e5;color:#fff}.ghost{background:#eee;color:#333}
.quick{display:flex;gap:8px;margin-top:12px}.quick button{flex:1;padding:8px;font-size:12px;background:#eef2ff;color:#4338ca;border:1px solid #c7d2fe}
.hint{font-size:12px;color:#888;margin-top:14px}</style></head><body>
<div class="c"><h2>设置服务器地址</h2>
<p>校园网内其他人无需映射，直接用内网地址即可；若你自己在本机做了 Termius/端口映射，可切到本机地址。也可手动填写任意地址。</p>
<input id="u" value="${current.replace(/"/g, '&quot;')}" placeholder="http://10.50.193.12:8188/" />
<div class="quick">
<button id="q1">校园网地址 10.50.193.12:8188</button>
<button id="q2">本机映射 127.0.0.1:8188</button>
</div>
<div class="row"><button class="ghost" id="cancel">取消</button><button class="primary" id="ok">保存并打开</button></div>
<div class="hint">提示：改地址后如果打不开，先确认电脑在校园网内、且服务器 8188 正在运行。</div></div>
<script>
document.getElementById('ok').onclick=()=>window.desktopAPI.setServerUrl(document.getElementById('u').value);
document.getElementById('cancel').onclick=()=>window.desktopAPI.cancelSettings();
document.getElementById('q1').onclick=()=>document.getElementById('u').value='http://10.50.193.12:8188/';
document.getElementById('q2').onclick=()=>document.getElementById('u').value='http://127.0.0.1:8188/';
document.getElementById('u').addEventListener('keydown',e=>{if(e.key==='Enter')document.getElementById('ok').click()});
<\/script></body></html>`;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1360,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    title: '惠大马良 · 生图工作台',
    icon: path.join(__dirname, 'icon.ico'),
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  mainWindow.setMenuBarVisibility(false);
  showHtml(buildNoticeHtml('loading', currentUrl));

  mainWindow.webContents.on('did-fail-load', (_evt, _code, desc, validatedURL, isMainFrame) => {
    if (isMainFrame && /^https?:/i.test(validatedURL || '')) showErrorPage(validatedURL || currentUrl, desc);
  });
  mainWindow.webContents.on('did-finish-load', () => {
    if (mainWindow && !mainWindow.isDestroyed() && /^https?:/i.test(mainWindow.webContents.getURL())) stopReconnect();
  });
  mainWindow.on('close', (e) => { if (!isQuitting) { e.preventDefault(); mainWindow.hide(); } });
  mainWindow.on('closed', () => { mainWindow = null; stopReconnect(); });
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
}

function refreshTray() {
  if (!tray) return;
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: '打开窗口', click: () => { if (mainWindow) { mainWindow.show(); mainWindow.focus(); } } },
    { label: '设置服务器地址', click: askServerUrl },
    { label: '重新加载网页', click: async () => { const u = await pickReachableUrl(8000); loadPage(u || loadUrl()); } },
    { type: 'separator' },
    { label: '退出', click: () => { isQuitting = true; app.quit(); } },
  ]));
}

function createTray() {
  try {
    tray = new Tray(nativeImage.createFromPath(path.join(__dirname, 'icon.png')));
    tray.setToolTip('惠大马良 · 生图工作台');
    refreshTray();
    tray.on('click', () => {
      if (mainWindow) mainWindow.isVisible() ? mainWindow.hide() : (mainWindow.show(), mainWindow.focus());
    });
  } catch (e) {}
}

ipcMain.on('desktop-notify', (_evt, payload) => {
  const { title, body, type } = payload || {};
  if (!Notification.isSupported()) return;
  const n = new Notification({
    title: title || (type === 'error' ? '生成失败' : '生成完成'),
    body: body || '',
    icon: path.join(__dirname, 'icon.png'),
  });
  n.show();
});

ipcMain.on('open-server-settings', askServerUrl);
ipcMain.on('set-server-url', (_evt, url) => { navigate(url); });
ipcMain.on('cancel-settings', () => { loadPage(loadUrl()); });
ipcMain.on('retry-server', async () => {
  const u = await pickReachableUrl(10000);
  if (u) { stopReconnect(); loadPage(u); }
  else showErrorPage(currentUrl, '重试后仍无法连接，请检查 Termius 隧道或校园网。');
});

app.whenReady().then(async () => {
  createWindow();
  createTray();
  // 首次启动时等待隧道/网络就绪（Termius 常常比桌面软件晚几秒建立映射）。
  const u = await pickReachableUrl(45000);
  if (u) loadPage(u);
  else showErrorPage(currentUrl, '启动等待超时，已开启自动重连，隧道恢复后会自动载入。');
});
app.on('before-quit', () => { isQuitting = true; });
app.on('window-all-closed', () => {});
app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
