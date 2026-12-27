const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('monitorAPI', {
  getServerUrl: () => ipcRenderer.invoke('monitor:get-url'),
  setServerUrl: (url) => ipcRenderer.invoke('monitor:set-url', url),
  probeServers: () => ipcRenderer.invoke('monitor:probe'),
  refresh: () => ipcRenderer.send('monitor:refresh'),
  notify: (title, body) => ipcRenderer.send('monitor:notify', { title, body }),
  markFeedbackRead: (payload) => ipcRenderer.invoke('monitor:feedback-read', payload || {}),
  onState: (cb) => ipcRenderer.on('monitor:state', (_e, payload) => cb(payload)),
  onServerChanged: (cb) => ipcRenderer.on('monitor:server-changed', (_e, url) => cb(url)),
  onAskSettings: (cb) => ipcRenderer.on('monitor:ask-settings', () => cb()),
});
