import type { ReactNode } from 'react';

interface GoDeeperProps {
  title: string;
  subtitle?: string;
  children: ReactNode;
}

export function GoDeeper({ title, subtitle = 'Under the hood · Optional deeper read', children }: GoDeeperProps) {
  return (
    <details className="go-deeper">
      <summary className="go-deeper-summary">
        <span className="go-deeper-icon" aria-hidden="true">
          ▸
        </span>
        <span className="go-deeper-title-wrap">
          <span className="go-deeper-title">Go Deeper: {title}</span>
          <span className="go-deeper-sub">{subtitle}</span>
        </span>
      </summary>
      <div className="go-deeper-content">{children}</div>
    </details>
  );
}
