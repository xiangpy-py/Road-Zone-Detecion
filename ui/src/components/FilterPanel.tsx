import type { ClassInfo, SchemeInfo } from "../types";

interface Props {
  classes: ClassInfo[];
  selected: Set<number>;
  onToggle: (id: number) => void;
  onAll: () => void;
  onNone: () => void;
  counts: Map<number, number>;
  conf: number;
  onConf: (value: number) => void;
  scheme: SchemeInfo | null;
  onResetConf: () => void;
  showLabels: boolean;
  onShowLabels: (value: boolean) => void;
}

export function FilterPanel(props: Props) {
  const { classes, selected, counts } = props;
  return (
    <section className="panel filter-panel">
      <div className="panel-head">
        <span>筛选</span>
        <div className="panel-actions">
          <button type="button" className="link" onClick={props.onAll}>
            全选
          </button>
          <button type="button" className="link" onClick={props.onNone}>
            清空
          </button>
        </div>
      </div>

      <div className="conf-block">
        <div className="conf-head">
          <span>置信度阈值</span>
          <span className="conf-value">{props.conf.toFixed(2)}</span>
        </div>
        <input
          type="range"
          min={0.02}
          max={0.95}
          step={0.01}
          value={props.conf}
          onChange={(event) => props.onConf(Number(event.target.value))}
        />
        <div className="conf-foot">
          <span>推理下限 0.02</span>
          {props.scheme && (
            <button type="button" className="link" onClick={props.onResetConf}>
              方案默认 {props.scheme.conf}
            </button>
          )}
        </div>
      </div>

      <div className="class-list">
        {classes.map((item) => (
          <label key={item.id} className={`class-row ${selected.has(item.id) ? "" : "off"}`}>
            <input
              type="checkbox"
              checked={selected.has(item.id)}
              onChange={() => props.onToggle(item.id)}
            />
            <span className="swatch" style={{ background: item.color }} />
            <span className="class-name">{item.name_zh}</span>
            <span className="class-code">{item.name}</span>
            <span className="class-count">{counts.get(item.id) ?? 0}</span>
          </label>
        ))}
      </div>

      <label className="switch-row">
        <input
          type="checkbox"
          checked={props.showLabels}
          onChange={(event) => props.onShowLabels(event.target.checked)}
        />
        <span>显示类别与置信度标签</span>
      </label>
    </section>
  );
}
