// 通用线性图标（16px 描边，跟随 currentColor）

const base = {
  width: 16,
  height: 16,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.8,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': 'true',
};

export function IconDownload(props) {
  return (
    <svg {...base} {...props}>
      <path d="M12 3.5v11M7.5 10.5 12 15l4.5-4.5M4.5 19.5h15" />
    </svg>
  );
}

export function IconCanvas(props) {
  return (
    <svg {...base} {...props}>
      <rect x="3.5" y="4.5" width="17" height="15" rx="2.5" />
      <circle cx="8.8" cy="9.4" r="1.5" />
      <path d="M4.5 17.5l4.8-4.8 3.6 3.6 2.8-2.8 4 4" />
    </svg>
  );
}

export function IconCopy(props) {
  return (
    <svg {...base} {...props}>
      <rect x="8.5" y="8.5" width="11" height="12" rx="2" />
      <path d="M15.5 8.5v-2a2 2 0 0 0-2-2h-8a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h3" />
    </svg>
  );
}

export function IconCheck(props) {
  return (
    <svg {...base} {...props}>
      <path d="M5 12.5l4.5 4.5L19 7.5" />
    </svg>
  );
}

export function IconClose(props) {
  return (
    <svg {...base} {...props}>
      <path d="M6 6l12 12M18 6 6 18" />
    </svg>
  );
}

export function IconImage(props) {
  return (
    <svg {...base} {...props}>
      <rect x="3.5" y="4.5" width="17" height="15" rx="2.5" />
      <circle cx="8.8" cy="9.4" r="1.5" />
      <path d="M4.5 17.5l4.8-4.8 3.6 3.6 2.8-2.8 4 4M12 8.5v3M10.5 10h3" />
    </svg>
  );
}

export function IconChevron(props) {
  return (
    <svg {...base} {...props}>
      <path d="M7 9.5l5 5 5-5" />
    </svg>
  );
}

export function IconRetry(props) {
  return (
    <svg {...base} {...props}>
      <path d="M20 12a8 8 0 1 1-2.6-5.9M20 4.5v4h-4" />
    </svg>
  );
}

export function IconAlert(props) {
  return (
    <svg {...base} {...props}>
      <path d="M12 4 3.5 19h17L12 4ZM12 10v4M12 16.8v.2" />
    </svg>
  );
}

export function IconArrowRight(props) {
  return (
    <svg {...base} {...props}>
      <path d="M5 12h14M13 6l6 6-6 6" />
    </svg>
  );
}

export function IconPlus(props) {
  return (
    <svg {...base} {...props}>
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

export function IconMinus(props) {
  return (
    <svg {...base} {...props}>
      <path d="M5 12h14" />
    </svg>
  );
}

export function IconFit(props) {
  return (
    <svg {...base} {...props}>
      <path d="M4 9V6a2 2 0 0 1 2-2h3M15 4h3a2 2 0 0 1 2 2v3M20 15v3a2 2 0 0 1-2 2h-3M9 20H6a2 2 0 0 1-2-2v-3" />
      <rect x="9" y="9" width="6" height="6" rx="1" />
    </svg>
  );
}

export function IconTrash(props) {
  return (
    <svg {...base} {...props}>
      <path d="M4.5 7h15M9.5 7V5.5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1V7M6.5 7l.8 12a1.5 1.5 0 0 0 1.5 1.4h6.4a1.5 1.5 0 0 0 1.5-1.4l.8-12M10 11v5M14 11v5" />
    </svg>
  );
}

export function IconUpload(props) {
  return (
    <svg {...base} {...props}>
      <path d="M12 15.5v-11M7.5 9 12 4.5 16.5 9M4.5 19.5h15" />
    </svg>
  );
}

export function IconArrowDown(props) {
  return (
    <svg {...base} {...props}>
      <path d="M12 5v14M6 13l6 6 6-6" />
    </svg>
  );
}

/** 画笔：用于“局部重绘”入口 */
export function IconBrush(props) {
  return (
    <svg {...base} {...props}>
      <path d="M20 4.5c-3.5 1-7.5 4.6-9.5 7.5l1.8 1.8c2.9-2 6.5-6 7.7-9.3Z" />
      <path d="M10.3 12.2c-1.9.2-3.2 1.4-3.8 3.2-.4 1.2-1.1 1.9-2.5 2.3 1.3 1.4 3.6 2.2 5.4 1.8 1.9-.4 3.1-1.7 3.5-3.4" />
    </svg>
  );
}

/** 选择工具（箭头光标） */
export function IconCursor(props) {
  return (
    <svg {...base} {...props}>
      <path d="M6 3.5 18 11l-5.2 1.1L9.8 18 6 3.5Z" />
    </svg>
  );
}

/** 手型工具（平移） */
export function IconHand(props) {
  return (
    <svg {...base} {...props}>
      <path d="M8 12V6.2a1.4 1.4 0 0 1 2.8 0V11M10.8 11V5a1.4 1.4 0 0 1 2.8 0v6M13.6 11V6.8a1.4 1.4 0 0 1 2.8 0V13c0 4-2.4 6.5-6.4 6.5-2.5 0-3.9-1.2-5-3l-1.7-3a1.4 1.4 0 0 1 2.2-1.7L8 13.5" />
    </svg>
  );
}

/** 连线（节点端口关系） */
export function IconLink(props) {
  return (
    <svg {...base} {...props}>
      <path d="M9.5 14.5 14.5 9.5M7.8 17.2l-1 1a3.2 3.2 0 0 1-4.5-4.5l3-3a3.2 3.2 0 0 1 4.5 0M16.2 6.8l1-1a3.2 3.2 0 0 1 4.5 4.5l-3 3a3.2 3.2 0 0 1-4.5 0" />
    </svg>
  );
}

/** 小地图开关 */
export function IconMap(props) {
  return (
    <svg {...base} {...props}>
      <rect x="3.5" y="5" width="17" height="14" rx="2" />
      <path d="M3.5 15.5 8.5 11l3 3 3-3.5 6 5" />
      <circle cx="8.5" cy="9" r="1.1" />
    </svg>
  );
}

/** 画幅比例示意图：按比例画出的小矩形 */
export function RatioGlyph({ ratio, size = 16 }) {
  if (ratio === 'auto') {
    return (
      <svg width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <rect x="2" y="3.5" width="11" height="9" rx="2" stroke="currentColor" strokeWidth="1.5" strokeDasharray="2.4 2" />
        <circle cx="13" cy="12.5" r="2.4" fill="currentColor" />
      </svg>
    );
  }
  const [w, h] = ratio.split(':').map(Number);
  const ar = w / h;
  let rw;
  let rh;
  if (ar >= 1) {
    rw = 16;
    rh = Math.max(5, Math.round(16 / ar));
  } else {
    rh = 16;
    rw = Math.max(5, Math.round(16 * ar));
  }
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      <rect x={(16 - rw) / 2} y={(16 - rh) / 2} width={rw} height={rh} rx={2} fill="currentColor" />
    </svg>
  );
}
