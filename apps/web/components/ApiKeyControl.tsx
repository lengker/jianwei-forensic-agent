'use client';

import { useEffect, useRef, useState } from 'react';
import { Icon } from './Icon';
import { getApiKey, setApiKey } from '@/lib/auth';

interface Props {
  /** Called after the key is applied so the parent can re-fetch. */
  onApplied?: () => void;
}

/**
 * Operator key entry.
 *
 * The platform is open when the backend has no ``API_KEY`` configured.
 * Once a key is required, it is entered here and kept in
 * ``sessionStorage`` — it never reaches the disk.
 */
export function ApiKeyControl({ onApplied }: Props) {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState('');
  const [saved, setSaved] = useState(false);
  const popRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setValue(getApiKey());
  }, []);

  useEffect(() => {
    if (!open) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (popRef.current && !popRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [open]);

  const active = !!getApiKey();

  const apply = () => {
    setApiKey(value);
    setSaved(true);
    setTimeout(() => {
      setSaved(false);
      setOpen(false);
    }, 1000);
    onApplied?.();
  };

  return (
    <div style={{ position: 'relative' }} ref={popRef}>
      <button
        type="button"
        className={`chip ${active ? 'ok' : ''}`}
        onClick={() => setOpen((prev) => !prev)}
        title="设置访问密钥"
        style={{ cursor: 'pointer', border: '1px solid var(--rule)' }}
      >
        <span className="dot" />
        <span className="ico" style={{ display: 'grid', placeItems: 'center' }}>
          <Icon name="shield" size={11} />
        </span>
        {active ? '已认证' : '未认证'}
      </button>

      {open && (
        <div
          className="auth-pop"
          style={{
            position: 'absolute',
            right: 0,
            top: 'calc(100% + 10px)',
            zIndex: 100,
            width: 290,
            animation: 'fadeInUp 0.2s ease both',
          }}
          onClick={(e) => e.stopPropagation()}
        >
          <div
            style={{
              background: 'var(--panel)',
              border: '1px solid var(--rule-strong)',
              borderRadius: 'var(--r-lg)',
              boxShadow: 'var(--shadow-pop)',
              padding: '16px',
              backdropFilter: 'blur(16px)',
            }}
          >
            <div
              style={{
                fontSize: 13,
                fontWeight: 600,
                marginBottom: 6,
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                color: 'var(--ink)',
              }}
            >
              <span
                style={{
                  display: 'grid',
                  placeItems: 'center',
                  width: 22,
                  height: 22,
                  borderRadius: 'var(--r)',
                  background: 'var(--teal-soft)',
                  color: 'var(--teal)',
                  border: '1px solid var(--teal-line)',
                }}
              >
                <Icon name="shield" size={13} />
              </span>
              访问密钥验证
            </div>
            <div
              style={{
                fontSize: 11.5,
                color: 'var(--ink-dim)',
                marginBottom: 12,
                lineHeight: 1.5,
              }}
            >
              后端设置了 <code style={{ fontFamily: 'var(--mono)', color: 'var(--teal)' }}>API_KEY</code>{' '}
              时需要填写。密钥仅保存在当前会话内存中，不写入磁盘。
            </div>
            <input
              type="password"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') apply();
                if (e.key === 'Escape') setOpen(false);
              }}
              placeholder="请输入 X-API-Key"
              autoFocus
              style={{
                width: '100%',
                padding: '8px 10px',
                borderRadius: 'var(--r-md)',
                border: '1px solid var(--rule-strong)',
                background: 'var(--panel-2)',
                color: 'var(--ink)',
                fontFamily: 'var(--mono)',
                fontSize: 12,
                marginBottom: 12,
                outline: 'none',
                boxSizing: 'border-box',
              }}
            />
            <div style={{ display: 'flex', gap: 6 }}>
              <button
                type="button"
                className="btn btn-primary"
                style={{ flex: 1, padding: '6px 12px', fontSize: 12 }}
                onClick={apply}
              >
                <Icon name="check" size={12} />
                {saved ? '已生效' : '应用密钥'}
              </button>
              <button
                type="button"
                className="btn"
                style={{ padding: '6px 10px', fontSize: 12 }}
                onClick={() => {
                  setApiKey('');
                  setValue('');
                  onApplied?.();
                }}
              >
                清除
              </button>
              <button
                type="button"
                className="btn btn-ghost"
                style={{ padding: '6px 10px', fontSize: 12 }}
                onClick={() => setOpen(false)}
              >
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
