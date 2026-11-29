import type { Metadata, Viewport } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: {
    default: '鉴微 Jianwei · 多模态数字取证智能体',
    template: '%s · 鉴微 Jianwei',
  },
  description:
    '图像篡改定位、视频深度伪造检测、生理信号取证、音频伪造检测 —— 统一证据链与可审计检验记录。',
  applicationName: 'Forensic Inspection Console',
  robots: { index: false },
};

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: '#f6f8fc',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
