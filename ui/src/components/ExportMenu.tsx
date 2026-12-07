import { useEffect, useRef, useState } from "react";

export interface ExportAction {
  key: string;
  label: string;
  description: string;
  enabled: boolean;
  reason?: string;
  onSelect: () => void;
}

interface Props {
  actions: ExportAction[];
}

function DownloadIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
      <path
        d="M8 2v7m0 0 3-3m-3 3L5 6M3 11v2h10v-2"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ChevronIcon({ open }: { open: boolean }) {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      aria-hidden="true"
      className={`chevron ${open ? "open" : ""}`}
    >
      <path
        d="m4 6 4 4 4-4"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function ExportMenu({ actions }: Props) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setOpen(false);
      buttonRef.current?.focus();
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <div className="export-menu" ref={rootRef}>
      <button
        ref={buttonRef}
        type="button"
        className={`btn export-toggle ${open ? "open" : ""}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <DownloadIcon />
        导出
        <ChevronIcon open={open} />
      </button>

      {open && (
        <div className="export-popover" role="menu" aria-label="导出">
          <div className="export-popover-head">
            <strong>导出当前结果</strong>
            <span>使用当前阈值与类别筛选</span>
          </div>

          {actions.map((action) => (
            <button
              key={action.key}
              type="button"
              role="menuitem"
              className={`export-item ${action.enabled ? "" : "disabled"}`}
              disabled={!action.enabled}
              onClick={() => {
                if (!action.enabled) return;
                setOpen(false);
                action.onSelect();
              }}
            >
              <span
                className={`export-dot ${action.enabled ? "ok" : ""}`}
                aria-hidden="true"
              />
              <span className="export-item-main">
                <span className="export-item-label">{action.label}</span>
                <span className="export-item-desc">{action.description}</span>
                {!action.enabled && action.reason && (
                  <span className="export-item-reason">{action.reason}</span>
                )}
              </span>
            </button>
          ))}

          <div className="export-popover-foot">
            图片和视频会复用已检测的结果，缺失时才重新推理。
          </div>
        </div>
      )}
    </div>
  );
}
