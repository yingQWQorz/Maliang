// 聊天记录持久化（localStorage）：切页/刷新/重开浏览器后仍能看到历史生成结果
const KEY = 'hdml-chat-messages';
const MAX_KEEP = 80;

function sanitize(m) {
  if (!m || typeof m !== 'object') return null;
  const usable = (x) => x && typeof x.url === 'string' && !x.url.startsWith('blob:');
  return {
    ...m,
    refs: (m.refs || []).filter(usable),
    images: (m.images || []).filter(usable),
    inpaint: m.inpaint?.previewUrl?.startsWith('blob:')
      ? { ...m.inpaint, previewUrl: '' }
      : m.inpaint,
  };
}

export function loadMessages() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '[]');
    if (!Array.isArray(raw)) return [];
    return raw
      .map(sanitize)
      .filter(Boolean)
      .map((m) =>
        m.role === 'ai' && m.status === 'loading'
          ? { ...m, status: 'error', error: '页面刷新后这次生成已中断，可点重试' }
          : m
      );
  } catch {
    return [];
  }
}

export function saveMessages(list) {
  try {
    const kept = (list || []).slice(-MAX_KEEP).map(sanitize).filter(Boolean);
    localStorage.setItem(KEY, JSON.stringify(kept));
  } catch {
    // 配额不足时忽略，不影响正常使用
  }
}
