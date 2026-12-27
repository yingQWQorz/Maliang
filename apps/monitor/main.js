const { app, BrowserWindow, Notification, ipcMain, Tray, Menu, nativeImage, shell } = require('electron');
const http = require('node:http');
const path = require('node:path');
const fs = require('node:fs');

// 软件渲染优先：避免部分 Windows 环境 Electron GPU 加速导致白屏
app.disableHardwareAcceleration();

const CANDIDATES = ['http://127.0.0.1:8188/', 'http://10.50.193.12:8188/'];
const CONFIG_PATH = path.join(app.getPath('userData'), 'monitor-config.json');
let currentUrl = CANDIDATES[0];
let mainWindow = null;
let tray = null;
let refreshTray = null;
let isQuitting = false;
let pollTimer = null;

function loadSaved() {
  try {
    const cfg = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
    if (cfg.serverUrl && /^https?:\/\//i.test(cfg.serverUrl)) return cfg.serverUrl;
  } catch (_) {}
  return null;
}
function saveUrl(url) {
  try { fs.writeFileSync(CONFIG_PATH, JSON.stringify({ serverUrl: url })); } catch (_) {}
}
function normalize(raw) {
  let u = String(raw || '').trim();
  if (!u) return CANDIDATES[0];
  if (!/^https?:\/\//i.test(u)) u = 'http://' + u;
  if (!u.endsWith('/')) u += '/';
  return u;
}
// 在主进程用 Node http 轮询，彻底绕开 file:// 的 CORS 限制
function fetchState(base, timeoutMs = 2500) {
  return new Promise((resolve, reject) => {
    let u;
    try { u = new URL('/api/monitor/state', normalize(base)); } catch (e) { return reject(e); }
    const req = http.get({ hostname: u.hostname, port: u.port, path: u.pathname, timeout: timeoutMs }, (res) => {
      let body = '';
      res.on('data', (c) => (body += c));
      res.on('end', () => {
        if (res.statusCode !== 200) return reject(new Error('HTTP ' + res.statusCode));
        try { resolve(JSON.parse(body)); } catch (_) { reject(new Error('响应格式错误')); }
      });
    });
    req.on('timeout', () => req.destroy(new Error('连接超时')));
    req.on('error', reject);
  });
}
async function postJson(base, pathname, payload, timeoutMs = 2500) {
  return new Promise((resolve, reject) => {
    let u;
    try { u = new URL(pathname, normalize(base)); } catch (e) { return reject(e); }
    const body = JSON.stringify(payload || {});
    const req = http.request({
      hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST', timeout: timeoutMs,
      headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) },
    }, (res) => {
      let text = '';
      res.on('data', (c) => (text += c));
      res.on('end', () => {
        if (res.statusCode !== 200) return reject(new Error('HTTP ' + res.statusCode));
        try { resolve(JSON.parse(text)); } catch (_) { reject(new Error('响应格式错误')); }
      });
    });
    req.on('timeout', () => req.destroy(new Error('连接超时')));
    req.on('error', reject);
    req.end(body);
  });
}
async function probeServers() {
  const ordered = [];
  const saved = loadSaved();
  if (saved) ordered.push(saved);
  for (const c of CANDIDATES) if (!ordered.includes(c)) ordered.push(c);
  for (const u of ordered) {
    try { await fetchState(u, 1500); return u; } catch (_) {}
  }
  return saved || CANDIDATES[0];
}
function pushState() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  fetchState(currentUrl).then(
    (data) => mainWindow.webContents.send('monitor:state', { ok: true, data, url: currentUrl }),
    (err) => mainWindow.webContents.send('monitor:state', { ok: false, error: err.message, url: currentUrl })
  );
}
function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pushState();
  pollTimer = setInterval(pushState, 2000);
}
function setServer(raw) {
  currentUrl = normalize(raw);
  saveUrl(currentUrl);
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send('monitor:server-changed', currentUrl);
  pushState();
  return currentUrl;
}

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

function loadAppIcon(size) {
  // 任务栏/窗口优先用 PNG 源图，避免 ico 小尺寸层模糊；失败则回退 ico
  try {
    const png = path.join(__dirname, 'icon.png');
    if (fs.existsSync(png)) {
      const img = nativeImage.createFromPath(png);
      if (!img.isEmpty()) {
        const s = Number(size) || 64;
        const resized = img.resize({ width: s, height: s, quality: 'best' });
        return resized;
      }
    }
  } catch (_) {}
  try {
    const ico = path.join(__dirname, 'icon.ico');
    if (fs.existsSync(ico)) {
      const img = nativeImage.createFromPath(ico);
      if (!img.isEmpty()) return img;
    }
  } catch (_) {}
  return null;
}

function createWindow() {
  const appIcon = loadAppIcon(64);
  mainWindow = new BrowserWindow({
    width: 1120,
    height: 760,
    minWidth: 820,
    minHeight: 560,
    title: '惠大马良 · 后台监控',
    icon: appIcon || path.join(__dirname, 'icon.ico'),
    autoHideMenuBar: true,
    backgroundColor: '#0f172a',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  mainWindow.setMenuBarVisibility(false);
  mainWindow.loadFile(path.join(__dirname, 'index.html'));
  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  mainWindow.on('close', (e) => { if (!isQuitting) { e.preventDefault(); mainWindow.hide(); } });
  mainWindow.on('closed', () => { mainWindow = null; });
}

refreshTray = () => {
  if (!tray) return;
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: '打开监控窗口', click: () => { if (mainWindow) { mainWindow.show(); mainWindow.focus(); } } },
    { label: '重新探测服务器', click: async () => setServer(await probeServers()) },
    { label: '设置服务器地址', click: () => {
      if (mainWindow) { mainWindow.show(); mainWindow.focus(); mainWindow.webContents.send('monitor:ask-settings'); }
    } },
    { type: 'separator' },
    { label: '退出', click: () => { isQuitting = true; app.quit(); } },
  ]));
};

function createTray() {
  try {
    tray = new Tray(loadAppIcon(32) || nativeImage.createFromPath(path.join(__dirname, 'icon.png')));
    tray.setToolTip('惠大马良 · 后台监控');
    refreshTray();
    tray.on('click', () => {
      if (mainWindow) mainWindow.isVisible() ? mainWindow.hide() : (mainWindow.show(), mainWindow.focus());
    });
  } catch (_) {}
}

ipcMain.handle('monitor:get-url', () => currentUrl);
ipcMain.handle('monitor:probe', async () => setServer(await probeServers()));
ipcMain.handle('monitor:set-url', (_evt, url) => setServer(url));
ipcMain.on('monitor:refresh', () => pushState());
ipcMain.on('monitor:open-settings', () => {
  if (mainWindow) mainWindow.webContents.send('monitor:ask-settings');
});
ipcMain.handle('monitor:feedback-read', (_evt, payload) => postJson(currentUrl, '/api/feedback/read', payload || {}));
ipcMain.on('monitor:notify', (_evt, { title, body }) => {
  if (!Notification.isSupported()) return;
  new Notification({ title: title || '后台监控', body: body || '', icon: path.join(__dirname, 'icon.png') }).show();
});

app.whenReady().then(async () => {
  currentUrl = await probeServers();
  createWindow();
  createTray();
  mainWindow.webContents.on('did-finish-load', () => {
    mainWindow.webContents.send('monitor:server-changed', currentUrl);
    startPolling();
  });
});
app.on('before-quit', () => { isQuitting = true; });
app.on('window-all-closed', () => {});
app.on('activate', () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
