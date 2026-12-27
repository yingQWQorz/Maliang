import { useState } from 'react';
import Header from './components/Header.jsx';
import ChatPage from './pages/ChatPage.jsx';
import CanvasPage from './pages/CanvasPage.jsx';

export default function App() {
  const [page, setPage] = useState('chat'); // 'chat' | 'canvas'
  // 画布「作为参考图」-> 对话页：待插入的参考图 {name,url}（name 为 ComfyUI input 目录文件名）
  const [pendingRef, setPendingRef] = useState(null);

  return (
    <div className="app-shell">
      <Header page={page} onNavigate={setPage} />
      <main className="app-main">
        {/* 两个页面常驻挂载，只切换显示：卸载 ChatPage 会丢失聊天记录和正在生成的任务 */}
        <div className="page-slot" style={{ display: page === 'chat' ? 'flex' : 'none' }}>
          <ChatPage
            onUseOnCanvas={() => setPage('canvas')}
            incomingRef={pendingRef}
            onIncomingRefConsumed={() => setPendingRef(null)}
          />
        </div>
        <div className="page-slot" style={{ display: page === 'canvas' ? 'flex' : 'none' }}>
          <CanvasPage
            onUseAsRef={(ref) => {
              setPendingRef(ref);
              setPage('chat');
            }}
          />
        </div>
      </main>
    </div>
  );
}
