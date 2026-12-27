const { contextBridge, ipcRenderer } = require('electron');

// 任务成功/失败时由网页调用 → 主进程发系统通知
contextBridge.exposeInMainWorld('desktopNotify', (payload) => {
  ipcRenderer.send('desktop-notify', payload || {});
});

// 设置页用的桥接（nodeIntegration 关闭，设置页无法直接 require electron）
contextBridge.exposeInMainWorld('desktopAPI', {
  setServerUrl: (url) => ipcRenderer.send('set-server-url', url),
  cancelSettings: () => ipcRenderer.send('cancel-settings'),
  openSettings: () => ipcRenderer.send('open-server-settings'),
  openServerSettings: () => ipcRenderer.send('open-server-settings'),
  retryServer: () => ipcRenderer.send('retry-server'),
});
