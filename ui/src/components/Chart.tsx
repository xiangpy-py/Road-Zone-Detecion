import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsCoreOption } from "echarts/core";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

type ChartInstance = ReturnType<typeof echarts.init>;

export function Chart({ option, height = 150 }: { option: EChartsCoreOption; height?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<ChartInstance | null>(null);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const chart = echarts.init(element, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(element);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    chartRef.current?.setOption(option, true);
  }, [option]);

  return <div ref={ref} style={{ height }} />;
}

export const axisStyle = {
  axisLabel: { color: "#667085", fontSize: 11 },
  axisLine: { lineStyle: { color: "#e4e8ee" } },
  axisTick: { show: false },
  splitLine: { lineStyle: { color: "#eef1f5" } },
};

export const tooltipStyle = {
  backgroundColor: "rgba(28, 36, 48, 0.92)",
  borderWidth: 0,
  textStyle: { color: "#f8fafc", fontSize: 12 },
};
