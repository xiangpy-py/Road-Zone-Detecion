import { useMemo } from "react";
import { Chart, axisStyle, tooltipStyle } from "./Chart";
import type { ClassInfo } from "../types";

export interface StatsData {
  classes: ClassInfo[];
  counts: Map<number, number>;
  confidences: number[];
  times: { label: string; ms: number }[];
  sampleLabel: string;
  sampleCount: number;
  totalDets: number;
  avgMs: number;
}

export function StatsCharts(props: StatsData) {
  const { classes, counts, confidences, times } = props;

  const classOption = useMemo(() => {
    const names = classes.map((item) => item.name_zh);
    const values = classes.map((item) => counts.get(item.id) ?? 0);
    return {
      animationDuration: 220,
      grid: { left: 6, right: 18, top: 6, bottom: 4, containLabel: true },
      tooltip: { ...tooltipStyle, trigger: "axis", axisPointer: { type: "shadow" } },
      xAxis: { type: "value", ...axisStyle, axisLabel: { ...axisStyle.axisLabel, fontSize: 10 } },
      yAxis: {
        type: "category",
        data: names,
        inverse: true,
        ...axisStyle,
        axisLabel: { color: "#475467", fontSize: 11 },
      },
      series: [
        {
          type: "bar",
          data: values.map((value, index) => ({
            value,
            itemStyle: {
              color: classes[index]?.color ?? "#2f6fed",
              borderRadius: [0, 4, 4, 0],
            },
          })),
          barMaxWidth: 11,
          label: { show: true, position: "right", color: "#667085", fontSize: 10 },
        },
      ],
    };
  }, [classes, counts]);

  const confOption = useMemo(() => {
    const bins = new Array(10).fill(0) as number[];
    for (const value of confidences) {
      const index = Math.min(9, Math.max(0, Math.floor(value * 10)));
      bins[index] += 1;
    }
    return {
      animationDuration: 220,
      grid: { left: 6, right: 12, top: 10, bottom: 4, containLabel: true },
      tooltip: { ...tooltipStyle, trigger: "axis" },
      xAxis: {
        type: "category",
        data: bins.map((_, index) => ((index + 1) / 10).toFixed(1)),
        ...axisStyle,
        axisLabel: { ...axisStyle.axisLabel, fontSize: 10 },
      },
      yAxis: { type: "value", ...axisStyle, axisLabel: { ...axisStyle.axisLabel, fontSize: 10 } },
      series: [
        {
          type: "bar",
          data: bins,
          itemStyle: { color: "#2f6fed", borderRadius: [3, 3, 0, 0] },
          barMaxWidth: 20,
        },
      ],
    };
  }, [confidences]);

  const timeOption = useMemo(() => {
    const limit = 80;
    const stride = Math.max(1, Math.ceil(times.length / limit));
    const sampled = times.filter((_, index) => index % stride === 0);
    return {
      animationDuration: 220,
      grid: { left: 6, right: 14, top: 10, bottom: 4, containLabel: true },
      tooltip: {
        ...tooltipStyle,
        trigger: "axis",
        formatter: (params: unknown) => {
          const list = params as { dataIndex: number; value: number }[];
          const item = sampled[list[0]?.dataIndex ?? 0];
          return item ? `${item.label}<br/>${item.ms.toFixed(1)} ms` : "";
        },
      },
      xAxis: {
        type: "category",
        data: sampled.map((item) => item.label),
        ...axisStyle,
        axisLabel: { show: false },
      },
      yAxis: { type: "value", ...axisStyle, axisLabel: { ...axisStyle.axisLabel, fontSize: 10 } },
      series: [
        {
          type: "bar",
          data: sampled.map((item) => Number(item.ms.toFixed(1))),
          itemStyle: { color: "#0e9384", borderRadius: [2, 2, 0, 0] },
          barMaxWidth: 10,
        },
      ],
    };
  }, [times]);

  return (
    <div className="stats-grid">
      <div className="chart-block">
        <h4>逐类数量</h4>
        <Chart option={classOption} height={168} />
      </div>
      <div className="chart-block">
        <h4>置信度分布</h4>
        <Chart option={confOption} height={168} />
      </div>
      <div className="chart-block">
        <h4>单帧耗时</h4>
        <Chart option={timeOption} height={168} />
      </div>
    </div>
  );
}
