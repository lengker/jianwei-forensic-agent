'use client';

import { useEffect, useState } from 'react';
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

  useEffect(() => {
    setValue(getApiKey());
  }, []);

  const active = !!getApiKey();

  const apply = () => {
    setApiKey(value);
    setSaved(true);
    setTimeout(() => setSaved(false), 1600);
    onApplied?.();
  };

  if (!open) {
    return (
      <button
        type="button"
        className={`chip ${active ? 'ok' : ''}`}
        onClick={() => setOpen(true)}
        title="设置访问密钥"
        style={{ cursor: 'pointer', border: '1px solid var(--rule)' }}
      >
        <span className="dot" />
        <span className="ico">
          <Icon name="shield" size={11} />
        </span>
        {active ? '已认证' : '未认证'}
      </button>
    );
  }

  return (
    <div
      className="auth-pop"
      style={{
        position: 'absolute',
        right: 0,
        top: 'calc(100% + 8px)',
        zIndex: 80,
        width: 268,
      }}
      onClick={(e) => e.stopPropagation()}
    >
      <div
        style={{
          background: 'var(--sheet)',
          border: '1px solid var(--rule)',
          borderRadius: 'var(--r-lg)',
          boxShadow: 'var(--shadow-pop)',
          padding: 14,
        }}
      >
        <div
          style={{
            fontSize: 12,
            fontWeight: 600,
            marginBottom: 3,
            display: 'flex',
            alignItems: 'center',
            gap: 6,
          }}
        >
          <Icon name="shield" size={13} />
          访问密钥
        </div>
        <div
          style={{
            fontSize: 11,
            color: 'var(--ink-faint)',
            marginBottom: 10,
            lineHeight: 1.5,
          }}
        >
          后端设置了 <code style={{ fontFamily: 'var(--mono)' }}>API_KEY</code> 时需要填写。
          密钥仅保存在本会话中。
        </div>
        <input
          type="password"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') apply();
            if (e.key === 'Escape') setOpen(false);
          }}
          placeholder="X-API-Key"
          autoFocus
          style={{
            width: '100%',
            padding: '7px 9px',
            borderRadius: 'var(--r)',
            border: '1px solid var(--rule)',
            background: 'var(--sheet-2)',
            color: 'var(--ink)',
            fontFamily: 'var(--mono)',
            fontSize: 12,
            marginBottom: 9,
          }}
        />
        <div style={{ display: 'flex', gap: 6 }}>
          <button type="button" className="btn btn-primary" style={{ flex: 1 }} onClick={apply}>
            <Icon name="check" size={13} />
            {saved ? '已保存' : '应用'}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setApiKey('');
              setValue('');
              onApplied?.();
            }}
          >
            清除
          </button>
          <button type="button" className="btn btn-ghost" onClick={() => setOpen(false)}>
            关闭
          </button>
        </div>
      </div>
    </div>
  );
}
