import type { Mode, ReadyPayload } from "../types";
import { ExportMenu, type ExportAction } from "./ExportMenu";

interface Props {
  ready: ReadyPayload | null;
  workerError: string | null;
  mode: Mode;
  onMode: (mode: Mode) => void;
  schemeKey: string;
  onScheme: (key: string) => void;
  onPickCustomModel: () => void;
  running: boolean;
  canRun: boolean;
  onRun: () => void;
  onCancel: () => void;
  onImportImages: () => void;
  onImportVideo: () => void;
  exportActions: ExportAction[];
  onOpenLog: () => void;
}

const CUSTOM_OPTION = "__custom__";

function Logo() {
  return (
    <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
      <rect x="1" y="1" width="30" height="30" rx="8" fill="#1c2430" />
      <path d="M16 6.5 L11 21 L21 21 Z" fill="#f28c28" />
      <path d="M13 14.2 L19 14.2 L20.2 17.4 L11.8 17.4 Z" fill="#f5f5f5" />
      <rect x="9.5" y="21.5" width="13" height="2.6" rx="1.1" fill="#f28c28" />
    </svg>
  );
}

function modeLabel(tile: number | null, imgsz: number): string {
  return tile ? `分块 ${tile}` : `整图 ${imgsz}`;
}

function schemeFile(model: string): string {
  return model.split(/[\\/]/).pop() ?? model;
}

function schemeTitle(scheme: ReadyPayload["schemes"][number]): string {
  return [
    `模型：${scheme.model}`,
    `架构：${scheme.arch || "未知"}`,
    `输入：${scheme.imgsz}×${scheme.imgsz}`,
    scheme.tile
      ? `推理：分块 ${scheme.tile}，重叠 ${scheme.overlap}${scheme.full_pass ? "，补一次整图" : ""}`
      : "推理：整图",
    `NMS IoU：${scheme.nms_iou}`,
    `max_det：${scheme.max_det}`,
    `默认 conf：${scheme.conf}`,
    scheme.note ? `说明：${scheme.note}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

export function TopBar(props: Props) {
  const { ready, workerError, mode, onMode, schemeKey, onScheme, running, canRun } = props;
  const schemes = ready?.schemes ?? [];
  const active = schemes.find((scheme) => scheme.key === schemeKey) ?? null;
  const missing = schemes.filter((scheme) => !scheme.available);

  const status = workerError
    ? { tone: "error", text: "worker 异常" }
    : ready
      ? { tone: "ok", text: "worker 就绪" }
      : { tone: "idle", text: "worker 启动中" };

  const hint = missing.length > 0
    ? `${missing.length} 个方案缺少模型文件`
    : running
      ? "检测进行中，完成后可导出"
      : mode === "video"
        ? "导入视频后开始检测，拖动时间轴查看逐帧结果"
        : "选好模型后开始检测；导出入口会说明还缺什么";

  return (
    <div className="topbar-wrap">
      <header className="topbar">
        <div className="brand">
          <Logo />
          <div className="brand-text">
            <strong>道路施工路障检测系统</strong>
            <span>ROADWork · 9 类设施 · ONNX 推理</span>
          </div>
        </div>

        <div className="segmented" role="tablist" aria-label="模式">
          <button
            type="button"
            className={mode === "image" ? "active" : ""}
            onClick={() => onMode("image")}
          >
            图片
          </button>
          <button
            type="button"
            className={mode === "video" ? "active" : ""}
            onClick={() => onMode("video")}
          >
            视频
          </button>
        </div>

        <label className="field scheme-field">
          <span>检测模型</span>
          <select
            value={schemeKey}
            onChange={(event) => {
              const value = event.target.value;
              if (value === CUSTOM_OPTION) props.onPickCustomModel();
              else onScheme(value);
            }}
            aria-label="选择检测模型"
          >
            {schemes.length === 0 && <option value="">未加载</option>}
            {schemes.map((scheme) => (
              <option key={scheme.key} value={scheme.key} disabled={!scheme.available}>
                {scheme.label} · {scheme.arch || "未知架构"} ·{" "}
                {scheme.tile ? "分块" : "整图"}
                {scheme.available ? "" : "（模型缺失）"}
              </option>
            ))}
            <option value={CUSTOM_OPTION}>自定义模型…（选择 ONNX 文件）</option>
          </select>
        </label>

        {active && (
          <div
            className={`model-plate ${active.available ? "" : "missing"}`}
            title={schemeTitle(active)}
          >
            <span className="model-plate-label">当前模型</span>
            <span className="model-plate-arch">{active.arch || "自定义模型"}</span>
            <span className="model-plate-mode">{modeLabel(active.tile, active.imgsz)}</span>
            <span className="model-plate-file mono">{schemeFile(active.model)}</span>
            {!active.available && <span className="model-plate-warn">模型缺失</span>}
          </div>
        )}

        <div className="actions">
          {running ? (
            <button type="button" className="btn danger" onClick={props.onCancel}>
              取消任务
            </button>
          ) : (
            <button type="button" className="btn primary" onClick={props.onRun} disabled={!canRun}>
              开始检测
            </button>
          )}
          <button
            type="button"
            className={`status-chip ${status.tone}`}
            onClick={props.onOpenLog}
            title="查看 worker 日志"
          >
            <span className="dot" />
            {status.text}
          </button>
        </div>
      </header>

      <div className="toolbar">
        <div className="tool-group">
          <button type="button" className="btn" onClick={props.onImportImages}>
            导入图片
          </button>
          <button type="button" className="btn" onClick={props.onImportVideo}>
            导入视频
          </button>
        </div>
        <div className="tool-divider" />
        <ExportMenu actions={props.exportActions} />
        <div className="toolbar-hint">{hint}</div>
      </div>

      {missing.length > 0 && (
        <div className="banner">
          <strong>模型文件缺失</strong>
          <span>
            {missing.map((scheme) => `${scheme.label}：${scheme.reason ?? scheme.model}`).join("；")}
          </span>
          <span className="banner-note">把导出的 ONNX 放到仓库 models/ 目录，或修改 config/schemes.yaml。</span>
        </div>
      )}
    </div>
  );
}
