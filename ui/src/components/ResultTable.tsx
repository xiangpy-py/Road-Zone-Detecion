import { useMemo, useState } from "react";
import { StatsCharts, type StatsData } from "./StatsPanel";
import type { ClassInfo, TableRow } from "../types";

interface Props {
  rows: TableRow[];
  classes: Map<number, ClassInfo>;
  open: boolean;
  onToggle: () => void;
  onLocate: (row: TableRow) => void;
  unitLabel: string;
  hasAnyResults: boolean;
  onResetFilters: () => void;
  stats: StatsData;
}

type SortKey = "conf" | "cls" | "ms";
type Tab = "table" | "stats";

const LIMIT = 2000;

export function ResultTable({
  rows,
  classes,
  open,
  onToggle,
  onLocate,
  unitLabel,
  hasAnyResults,
  onResetFilters,
  stats,
}: Props) {
  const [tab, setTab] = useState<Tab>("table");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "conf", desc: true });

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const base = needle
      ? rows.filter((row) => {
          const info = classes.get(row.cls);
          return (
            row.label.toLowerCase().includes(needle) ||
            (info?.name_zh ?? "").toLowerCase().includes(needle) ||
            (info?.name ?? "").toLowerCase().includes(needle)
          );
        })
      : rows;
    const direction = sort.desc ? -1 : 1;
    return [...base].sort((a, b) => {
      if (sort.key === "cls") return (a.cls - b.cls) * direction;
      return (a[sort.key] - b[sort.key]) * direction;
    });
  }, [rows, query, sort, classes]);

  const visible = filtered.slice(0, LIMIT);

  const toggleSort = (key: SortKey) => {
    setSort((current) =>
      current.key === key ? { key, desc: !current.desc } : { key, desc: true },
    );
  };

  const arrow = (key: SortKey) => (sort.key === key ? (sort.desc ? " ↓" : " ↑") : "");

  return (
    <section className={`results ${open ? "" : "collapsed"}`}>
      <div className="results-head">
        <div className="results-title">
          <button
            type="button"
            className="collapse-btn"
            onClick={onToggle}
            title={open ? "收起" : "展开"}
          >
            {open ? "▾" : "▸"}
          </button>
          <div className="tabs">
            <button
              type="button"
              className={tab === "table" ? "active" : ""}
              onClick={() => {
                setTab("table");
                if (!open) onToggle();
              }}
            >
              检测结果
              <span className="tab-count">{filtered.length}</span>
            </button>
            <button
              type="button"
              className={tab === "stats" ? "active" : ""}
              onClick={() => {
                setTab("stats");
                if (!open) onToggle();
              }}
            >
              统计
            </button>
          </div>
        </div>
        <div className="results-tools">
          {tab === "table" ? (
            <input
              className="search-input"
              type="search"
              placeholder="按文件或类别搜索"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          ) : (
            <span className="stats-summary">
              筛选后 <strong>{stats.totalDets}</strong> 个目标 · {stats.sampleCount}{" "}
              {stats.sampleLabel} · 平均 <strong>{stats.avgMs ? stats.avgMs.toFixed(0) : "-"}</strong> ms
            </span>
          )}
        </div>
      </div>

      {open &&
        (tab === "table" ? (
          <div className="results-body">
            <table>
              <thead>
                <tr>
                  <th>位置</th>
                  <th className="sortable" onClick={() => toggleSort("cls")}>
                    类别{arrow("cls")}
                  </th>
                  <th className="sortable" onClick={() => toggleSort("conf")}>
                    置信度{arrow("conf")}
                  </th>
                  <th>坐标 x1, y1, x2, y2</th>
                  <th className="sortable" onClick={() => toggleSort("ms")}>
                    耗时{arrow("ms")}
                  </th>
                </tr>
              </thead>
              <tbody>
                {visible.map((row) => {
                  const info = classes.get(row.cls);
                  return (
                    <tr key={row.key} onClick={() => onLocate(row)}>
                      <td className="cell-file" title={row.file}>
                        {row.label}
                      </td>
                      <td>
                        <span className="tag">
                          <span
                            className="swatch"
                            style={{ background: info?.color ?? "#2f6fed" }}
                          />
                          {info?.name_zh ?? row.cls}
                        </span>
                      </td>
                      <td className="mono">{row.conf.toFixed(3)}</td>
                      <td className="mono cell-box">
                        {row.box.map((value) => Math.round(value)).join(", ")}
                      </td>
                      <td className="mono">{row.ms.toFixed(1)}</td>
                    </tr>
                  );
                })}
                {visible.length === 0 && (
                  <tr>
                    <td colSpan={5} className="empty-row">
                      {hasAnyResults ? (
                        <span className="empty-inline">
                          当前阈值或类别下没有结果。
                          <button type="button" className="link" onClick={onResetFilters}>
                            重置筛选
                          </button>
                        </span>
                      ) : (
                        "还没有检测结果。导入图片或视频后点击“开始检测”。"
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
            {filtered.length > LIMIT && (
              <div className="table-note">仅显示前 {LIMIT} 条，导出 CSV 不受影响</div>
            )}
            {unitLabel && <div className="table-note">表格展示{unitLabel}的结果，CSV 导出包含全部帧</div>}
          </div>
        ) : (
          <StatsCharts {...stats} />
        ))}
    </section>
  );
}
