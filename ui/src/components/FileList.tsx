import { basename, fileSrc } from "../api";
import type { Mode } from "../types";

interface Props {
  mode: Mode;
  images: { path: string; name: string }[];
  active: string | null;
  counts: Record<string, number>;
  onSelect: (path: string) => void;
  onRemove: (path: string) => void;
  onClear: () => void;
  video: { path: string; name: string } | null;
  videoFrames: number | null;
  videoSchemeLabel: string | null;
}

export function FileList(props: Props) {
  return (
    <aside className="filelist">
      <div className="panel-head">
        <span>{props.mode === "image" ? `图片 · ${props.images.length}` : "视频"}</span>
        {props.mode === "image" && props.images.length > 0 && (
          <button type="button" className="link" onClick={props.onClear}>
            清空
          </button>
        )}
      </div>

      {props.mode === "video" ? (
        <div className="filelist-body">
          {props.video ? (
            <div className="video-card">
              <div className="video-card-title" title={props.video.path}>
                {props.video.name}
              </div>
              <div className="video-card-meta">
                {props.videoFrames
                  ? `${props.videoSchemeLabel ?? ""} · 已检测 ${props.videoFrames} 帧`
                  : "尚未检测，点击“开始检测”"}
              </div>
            </div>
          ) : (
            <div className="empty-hint">
              还没有视频。
              <br />
              点击上方“导入视频”选择 mp4 / mov / mkv。
            </div>
          )}
        </div>
      ) : (
        <div className="filelist-body">
          {props.images.length === 0 && (
            <div className="empty-hint">
              还没有图片。
              <br />
              点击上方“导入图片”或把文件拖进窗口。
            </div>
          )}
          {props.images.map((item) => {
            const count = props.counts[item.path] ?? 0;
            return (
              <div
                key={item.path}
                className={`file-item ${props.active === item.path ? "active" : ""}`}
                onClick={() => props.onSelect(item.path)}
                title={item.path}
              >
                <img className="thumb" src={fileSrc(item.path)} alt="" loading="lazy" />
                <div className="file-info">
                  <span className="file-name">{basename(item.path)}</span>
                  <span className="file-meta">{count > 0 ? `${count} 个目标` : "未检测"}</span>
                </div>
                <button
                  type="button"
                  className="file-remove"
                  title="从列表移除"
                  onClick={(event) => {
                    event.stopPropagation();
                    props.onRemove(item.path);
                  }}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>
      )}
    </aside>
  );
}
