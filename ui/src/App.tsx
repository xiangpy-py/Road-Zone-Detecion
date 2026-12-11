import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { api, basename, on, timestamp } from "./api";
import { FileList } from "./components/FileList";
import { FilterPanel } from "./components/FilterPanel";
import { ImageStage } from "./components/ImageStage";
import { ModelPickerDialog } from "./components/ModelPickerDialog";
import { ResultTable } from "./components/ResultTable";
import { TopBar } from "./components/TopBar";
import { VideoStage } from "./components/VideoStage";
import { frameResultAt } from "./lib/draw";
import type { ExportAction } from "./components/ExportMenu";
import type {
  CustomModelParams,
  Detection,
  ExportedPayload,
  ImageResult,
  JobDone,
  JobErrorPayload,
  JobProgress,
  Mode,
  ReadyPayload,
  TableRow,
  VideoPayload,
  WorkerSnapshot,
} from "./types";

type Notice = { kind: "info" | "success" | "error"; message: string };

type Job = {
  id: number;
  kind: "images" | "video" | "export";
  label: string;
  total: number;
  done: number;
  lastMs: number | null;
  startedAt: number;
};

const resultKey = (scheme: string, file: string) => `${scheme}|${file}`;
const IMAGE_RE = /\.(jpe?g|png|bmp|webp|tiff?)$/i;
const VIDEO_RE = /\.(mp4|mov|mkv|avi|webm|m4v)$/i;
const CSV_HEADER = ["文件", "类别ID", "类别", "置信度", "x1", "y1", "x2", "y2", "耗时ms"];
const CUSTOM_SCHEME = "custom";
const CUSTOM_OPTION = "__custom__";

const schemeMode = (scheme: { tile: number | null; imgsz: number } | null) =>
  scheme ? (scheme.tile ? `分块 ${scheme.tile}` : `整图 ${scheme.imgsz}`) : "";

export default function App() {
  const [snapshot, setSnapshot] = useState<WorkerSnapshot>({ ready: null, error: null, busy: null });
  const [schemeKey, setSchemeKey] = useState("");
  const [conf, setConf] = useState(0.25);
  const [selectedClasses, setSelectedClasses] = useState<Set<number>>(new Set());
  const [showLabels, setShowLabels] = useState(true);
  const [mode, setMode] = useState<Mode>("image");

  const [images, setImages] = useState<{ path: string; name: string }[]>([]);
  const [activeImage, setActiveImage] = useState<string | null>(null);
  const [video, setVideo] = useState<{ path: string; name: string } | null>(null);
  const [videoStep, setVideoStep] = useState(1);
  const [videoTime, setVideoTime] = useState(0);
  const [seek, setSeek] = useState<{ time: number; nonce: number } | null>(null);

  const [imageResults, setImageResults] = useState<Record<string, ImageResult>>({});
  const [videoPayload, setVideoPayload] = useState<VideoPayload | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [resultsOpen, setResultsOpen] = useState(true);
  const [logOpen, setLogOpen] = useState(false);
  const [logText, setLogText] = useState("");
  const [modelPickerOpen, setModelPickerOpen] = useState(false);

  const initialized = useRef(false);
  const pendingCustom = useRef(false);

  const notify = useCallback((kind: Notice["kind"], message: string) => {
    setNotice({ kind, message });
  }, []);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 7000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const applyReady = useCallback((payload: ReadyPayload) => {
    setSnapshot((prev) => ({ ready: payload, error: null, busy: prev.busy }));
    const custom = pendingCustom.current
      ? payload.schemes.find((scheme) => scheme.key === CUSTOM_SCHEME && scheme.available)
      : null;
    if (custom) {
      pendingCustom.current = false;
      setSchemeKey(CUSTOM_SCHEME);
      setConf(custom.conf);
      setImageResults((prev) => {
        const next = { ...prev };
        for (const key of Object.keys(next)) {
          if (next[key].scheme === CUSTOM_SCHEME) delete next[key];
        }
        return next;
      });
    } else {
      setSchemeKey((prev) => {
        if (prev && payload.schemes.some((scheme) => scheme.key === prev)) return prev;
        return payload.schemes.find((scheme) => scheme.available)?.key ?? payload.schemes[0]?.key ?? "";
      });
    }
    if (!initialized.current) {
      initialized.current = true;
      setSelectedClasses(new Set(payload.classes.map((item) => item.id)));
      const first = payload.schemes.find((scheme) => scheme.available) ?? payload.schemes[0];
      if (first) setConf(first.conf);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const unlisteners: UnlistenFn[] = [];
    const register = (promise: Promise<UnlistenFn>) => {
      promise
        .then((fn) => {
          if (alive) unlisteners.push(fn);
          else fn();
        })
        .catch(() => {});
    };

    api
      .workerState()
      .then((state) => {
        if (!alive) return;
        setSnapshot(state);
        if (state.ready) applyReady(state.ready);
      })
      .catch((error) => notify("error", `无法读取 worker 状态：${error}`));

    register(on<ReadyPayload>("worker-ready", applyReady));
    register(
      on<{ message: string }>("worker-error", (payload) => {
        setSnapshot((prev) => ({ ...prev, error: payload.message }));
        setJob(null);
      }),
    );
    register(
      on<JobProgress>("job-progress", (payload) => {
        setJob((current) =>
          current && current.id === payload.id
            ? {
                ...current,
                done: payload.done,
                total: payload.total || current.total,
                lastMs: payload.ms ?? current.lastMs,
              }
            : current,
        );
      }),
    );
    register(
      on<ImageResult & { id: number }>("job-result", (payload) => {
        setImageResults((prev) => ({ ...prev, [resultKey(payload.scheme, payload.file)]: payload }));
        setActiveImage((prev) => prev ?? payload.file);
      }),
    );
    register(
      on<VideoPayload & { id: number }>("job-video", (payload) => {
        setVideoPayload(payload);
        setVideo((prev) =>
          prev && prev.path === payload.path ? prev : { path: payload.path, name: basename(payload.path) },
        );
        setVideoTime(0);
        setMode("video");
      }),
    );
    register(
      on<JobDone>("job-done", (payload) => {
        setJob((current) => (current && current.id === payload.id ? null : current));
        if (payload.cancelled) notify("info", "任务已取消，worker 仍可继续使用");
      }),
    );
    register(
      on<JobErrorPayload>("job-error", (payload) => {
        notify("error", payload.message || "任务失败");
        setJob(null);
      }),
    );
    register(
      on<ExportedPayload>("export-done", (payload) => {
        notify("success", `已导出 ${payload.count} 项：${payload.path}`);
      }),
    );

    return () => {
      alive = false;
      unlisteners.forEach((fn) => fn());
    };
  }, [applyReady, notify]);

  useEffect(() => {
    let alive = true;
    let unlisten: UnlistenFn | undefined;
    getCurrentWebview()
      .onDragDropEvent(async (event) => {
        if (event.payload.type !== "drop") return;
        const paths = event.payload.paths;
        const droppedImages = paths.filter((path) => IMAGE_RE.test(path));
        const droppedVideo = paths.find((path) => VIDEO_RE.test(path));
        if (!droppedImages.length && !droppedVideo) return;
        // 先放行 asset 协议，否则拖进来的文件在 $HOME/$TEMP 之外时画布加载不出来。
        await api
          .allowAssets([...droppedImages, ...(droppedVideo ? [droppedVideo] : [])])
          .catch(() => {});
        if (droppedImages.length) {
          setImages((prev) => {
            const known = new Set(prev.map((item) => item.path));
            return [
              ...prev,
              ...droppedImages
                .filter((path) => !known.has(path))
                .map((path) => ({ path, name: basename(path) })),
            ];
          });
          setMode("image");
        }
        if (droppedVideo) {
          setVideo({ path: droppedVideo, name: basename(droppedVideo) });
          setVideoPayload(null);
          setMode("video");
        }
      })
      .then((fn) => {
        if (alive) unlisten = fn;
        else fn();
      })
      .catch(() => {});
    return () => {
      alive = false;
      unlisten?.();
    };
  }, []);

  useEffect(() => {
    if (mode !== "image") return;
    setActiveImage((prev) =>
      prev && images.some((item) => item.path === prev) ? prev : (images[0]?.path ?? null),
    );
  }, [images, mode]);

  const ready = snapshot.ready;
  const classes = ready?.classes ?? [];
  const classMap = useMemo(() => new Map(classes.map((item) => [item.id, item])), [classes]);
  const scheme = ready?.schemes.find((item) => item.key === schemeKey) ?? null;
  const running = job !== null;

  const allow = useCallback(
    (det: Detection) => det.conf >= conf && selectedClasses.has(det.cls),
    [conf, selectedClasses],
  );

  const currentResults = useMemo(
    () => Object.values(imageResults).filter((result) => result.scheme === schemeKey),
    [imageResults, schemeKey],
  );

  const classCounts = useMemo(() => {
    const counts = new Map<number, number>();
    for (const result of currentResults) {
      for (const det of result.dets) {
        if (allow(det)) counts.set(det.cls, (counts.get(det.cls) ?? 0) + 1);
      }
    }
    return counts;
  }, [currentResults, allow]);

  const imageCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const result of currentResults) {
      counts[result.file] = result.dets.filter(allow).length;
    }
    return counts;
  }, [currentResults, allow]);

  const activeResult = activeImage ? imageResults[resultKey(schemeKey, activeImage)] : undefined;
  const activeDets = useMemo(() => activeResult?.dets.filter(allow) ?? [], [activeResult, allow]);

  const currentFrame = useMemo(() => {
    if (!videoPayload) return null;
    return frameResultAt(videoPayload.frames, videoPayload.video.fps, videoTime);
  }, [videoPayload, videoTime]);

  const stats = useMemo(() => {
    const confidences: number[] = [];
    const times: { label: string; ms: number }[] = [];
    let total = 0;
    if (mode === "video") {
      for (const frame of videoPayload?.frames ?? []) {
        times.push({ label: `#${frame.frame}`, ms: frame.ms });
        for (const det of frame.dets) {
          if (allow(det)) {
            confidences.push(det.conf);
            total += 1;
          }
        }
      }
    } else {
      for (const result of currentResults) {
        times.push({ label: basename(result.file), ms: result.ms });
        for (const det of result.dets) {
          if (allow(det)) {
            confidences.push(det.conf);
            total += 1;
          }
        }
      }
    }
    const average = times.length ? times.reduce((sum, item) => sum + item.ms, 0) / times.length : 0;
    return {
      confidences,
      times,
      total,
      average,
      sampleCount: mode === "video" ? (videoPayload?.frames.length ?? 0) : currentResults.length,
      sampleLabel: mode === "video" ? "帧" : "张",
    };
  }, [mode, videoPayload, currentResults, allow]);

  const tableRows = useMemo<TableRow[]>(() => {
    if (mode === "video") {
      if (!currentFrame || !videoPayload) return [];
      const file = videoPayload.path;
      return currentFrame.dets.filter(allow).map((det, index) => ({
        key: `${file}#${currentFrame.frame}-${index}`,
        label: `${basename(file)} · ${currentFrame.t.toFixed(2)} s`,
        file,
        cls: det.cls,
        conf: det.conf,
        box: det.box,
        ms: currentFrame.ms,
        seekTime: currentFrame.t,
      }));
    }
    const rows: TableRow[] = [];
    for (const result of currentResults) {
      result.dets.filter(allow).forEach((det, index) => {
        rows.push({
          key: `${result.file}#${index}`,
          label: basename(result.file),
          file: result.file,
          cls: det.cls,
          conf: det.conf,
          box: det.box,
          ms: result.ms,
        });
      });
    }
    return rows;
  }, [mode, currentFrame, videoPayload, currentResults, allow]);

  const csvRows = useMemo(() => {
    const rows: string[][] = [];
    const push = (file: string, det: Detection, ms: number) => {
      rows.push([
        file,
        String(det.cls),
        classMap.get(det.cls)?.name_zh ?? String(det.cls),
        det.conf.toFixed(4),
        ...det.box.map((value) => String(Math.round(value))),
        ms.toFixed(1),
      ]);
    };
    if (mode === "video") {
      for (const frame of videoPayload?.frames ?? []) {
        for (const det of frame.dets) {
          if (allow(det)) push(`${videoPayload?.path}#frame=${frame.frame}`, det, frame.ms);
        }
      }
    } else {
      for (const result of currentResults) {
        for (const det of result.dets) {
          if (allow(det)) push(result.file, det, result.ms);
        }
      }
    }
    return rows;
  }, [mode, videoPayload, currentResults, allow, classMap]);

  const selectScheme = (key: string) => {
    if (key === CUSTOM_OPTION) {
      setModelPickerOpen(true);
      return;
    }
    if (key === schemeKey) return;
    const target = ready?.schemes.find((item) => item.key === key);
    setSchemeKey(key);
    if (target) setConf(target.conf);
    if (
      target &&
      images.length > 0 &&
      !running &&
      !Object.values(imageResults).some((result) => result.scheme === target.key)
    ) {
      notify(
        "info",
        `已切换到 ${target.arch || target.label}（${schemeMode(target)}），当前图片需要重新检测`,
      );
    }
  };

  const toggleClass = (id: number) => {
    setSelectedClasses((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const importImages = async () => {
    try {
      const paths = await api.pickImages();
      if (!paths.length) return;
      setImages((prev) => {
        const known = new Set(prev.map((item) => item.path));
        return [
          ...prev,
          ...paths.filter((path) => !known.has(path)).map((path) => ({ path, name: basename(path) })),
        ];
      });
      setMode("image");
    } catch (error) {
      notify("error", String(error));
    }
  };

  const importVideo = async () => {
    try {
      const path = await api.pickVideo();
      if (!path) return;
      setVideo({ path, name: basename(path) });
      setVideoPayload(null);
      setVideoTime(0);
      setMode("video");
    } catch (error) {
      notify("error", String(error));
    }
  };

  const runDetection = async () => {
    if (!scheme) {
      notify("error", "请先选择检测方案");
      return;
    }
    if (!scheme.available) {
      notify("error", scheme.reason ?? "当前方案的模型不可用");
      return;
    }
    try {
      if (mode === "video") {
        if (!video) {
          notify("info", "请先导入视频");
          return;
        }
        const id = await api.startVideo(video.path, scheme.key, videoStep);
        setJob({
          id,
          kind: "video",
          label: `检测视频 · ${scheme.label}`,
          total: 0,
          done: 0,
          lastMs: null,
          startedAt: Date.now(),
        });
      } else {
        if (!images.length) {
          notify("info", "请先导入图片");
          return;
        }
        const id = await api.startImages(
          images.map((item) => item.path),
          scheme.key,
        );
        setJob({
          id,
          kind: "images",
          label: `检测 ${images.length} 张图片 · ${scheme.label}`,
          total: images.length,
          done: 0,
          lastMs: null,
          startedAt: Date.now(),
        });
      }
    } catch (error) {
      notify("error", String(error));
    }
  };

  const cancelJob = async () => {
    try {
      await api.cancel();
    } catch (error) {
      notify("error", String(error));
    }
  };

  const registerCustomModel = (params: CustomModelParams) => {
    pendingCustom.current = true;
    api
      .registerCustomModel(params)
      .then(() => {
        setModelPickerOpen(false);
        notify("info", "正在加载自定义模型，完成后自动切换");
      })
      .catch((error) => {
        pendingCustom.current = false;
        notify("error", String(error));
      });
  };

  const exportCsv = async () => {
    if (running) {
      notify("info", "检测进行中，完成后可导出 CSV");
      return;
    }
    if (!csvRows.length) {
      notify("info", "当前筛选下没有结果，先完成检测或调低置信度阈值");
      return;
    }
    try {
      const path = await api.pickSavePath(
        `检测结果-${schemeKey || "scheme"}-${timestamp()}.csv`,
        "CSV",
        ["csv"],
      );
      if (!path) return;
      const saved = await api.exportCsv(path, CSV_HEADER, csvRows);
      notify("success", `CSV 已保存：${saved}`);
    } catch (error) {
      notify("error", String(error));
    }
  };

  const exportImages = async () => {
    if (!scheme) {
      notify("error", "请先选择检测模型");
      return;
    }
    if (!scheme.available) {
      notify("error", scheme.reason ?? "当前模型不可用");
      return;
    }
    if (!images.length) {
      notify("info", "先导入图片再导出标注图片");
      return;
    }
    if (running) {
      notify("info", "检测进行中，完成后可导出标注图片");
      return;
    }
    try {
      const directory = await api.pickDirectory();
      if (!directory) return;
      const id = await api.exportImages(
        images.map((item) => item.path),
        scheme.key,
        conf,
        [...selectedClasses],
        directory,
      );
      setJob({
        id,
        kind: "export",
        label: "导出标注图片",
        total: images.length,
        done: 0,
        lastMs: null,
        startedAt: Date.now(),
      });
    } catch (error) {
      notify("error", String(error));
    }
  };

  const exportVideo = async () => {
    if (!scheme) {
      notify("error", "请先选择检测模型");
      return;
    }
    if (!scheme.available) {
      notify("error", scheme.reason ?? "当前模型不可用");
      return;
    }
    if (!video) {
      notify("info", "先在视频模式导入视频再导出");
      return;
    }
    if (running) {
      notify("info", "检测进行中，完成后可导出带框视频");
      return;
    }
    try {
      const stem = video.name.replace(/\.[^.]+$/, "");
      const path = await api.pickSavePath(`带框-${stem}.mp4`, "视频", ["mp4"]);
      if (!path) return;
      const id = await api.exportVideo(
        video.path,
        scheme.key,
        conf,
        [...selectedClasses],
        videoStep,
        path,
      );
      setJob({
        id,
        kind: "export",
        label: "导出带框视频",
        total: 0,
        done: 0,
        lastMs: null,
        startedAt: Date.now(),
      });
    } catch (error) {
      notify("error", String(error));
    }
  };

  const exportActions: ExportAction[] = [
    {
      key: "csv",
      label: "检测结果 CSV",
      description: `${csvRows.length} 条结果 · UTF-8 BOM，Excel 可直接打开`,
      enabled: csvRows.length > 0 && !running,
      reason: running
        ? "检测进行中，完成后可导出"
        : "先完成检测，且当前筛选下至少有一条结果",
      onSelect: exportCsv,
    },
    {
      key: "images",
      label: "标注图片 JPG",
      description: images.length
        ? `按当前阈值与类别重绘 ${images.length} 张图片`
        : "导入图片后可导出",
      enabled: Boolean(scheme?.available) && images.length > 0 && !running,
      reason: !scheme
        ? "请先选择检测模型"
        : !scheme.available
          ? (scheme.reason ?? "当前模型不可用")
          : images.length === 0
            ? "先导入图片"
            : "检测进行中，完成后可导出",
      onSelect: exportImages,
    },
    {
      key: "video",
      label: "带框视频 MP4",
      description: video
        ? ready?.ffmpeg === false
          ? "按当前阈值与类别重绘；未检测到 ffmpeg，改用 OpenCV 编码（无音频）"
          : "按当前阈值与类别重绘，尽量保留原音频"
        : "视频模式下可用",
      enabled: Boolean(scheme?.available) && Boolean(video) && !running,
      reason: !scheme
        ? "请先选择检测模型"
        : !scheme.available
          ? (scheme.reason ?? "当前模型不可用")
          : !video
            ? "先在视频模式导入视频"
            : "检测进行中，完成后可导出",
      onSelect: exportVideo,
    },
  ];

  const resetFilters = () => {
    if (scheme) setConf(scheme.conf);
    setSelectedClasses(new Set(classes.map((item) => item.id)));
  };

  const openLog = async () => {
    try {
      setLogText(await api.readLog());
    } catch (error) {
      setLogText(String(error));
    }
    setLogOpen(true);
  };

  const restartWorker = async () => {
    try {
      await api.restartWorker();
      notify("info", "正在重启 worker");
    } catch (error) {
      notify("error", String(error));
    }
  };

  const locate = (row: TableRow) => {
    if (row.seekTime !== undefined) {
      setSeek({ time: row.seekTime, nonce: Date.now() });
    } else {
      setMode("image");
      setActiveImage(row.file);
    }
  };

  const canRun =
    Boolean(scheme?.available) &&
    !running &&
    (mode === "image" ? images.length > 0 : Boolean(video));

  const stage =
    mode === "image" ? (
      activeImage ? (
        <ImageStage
          path={activeImage}
          dets={activeDets}
          classes={classMap}
          showLabels={showLabels}
          hasResult={Boolean(activeResult)}
          resultError={activeResult?.error}
          schemeLabel={scheme ? `${scheme.arch || scheme.label} · ${schemeMode(scheme)}` : undefined}
        />
      ) : (
        <div className="empty-state">
          <h2>导入图片开始检测</h2>
          <p>支持 jpg / png / bmp / webp，可多选，也可以直接把文件拖进窗口。</p>
          <ol className="empty-steps">
            <li><span>1</span>导入图片</li>
            <li><span>2</span>选择模型并开始检测</li>
            <li><span>3</span>筛选结果并导出</li>
          </ol>
          {scheme && (
            <div className="empty-model">
              当前模型 <strong>{scheme.arch || scheme.label}</strong> · {schemeMode(scheme)} ·{" "}
              <span className="mono">{basename(scheme.model)}</span>
            </div>
          )}
          <div className="empty-actions">
            <button type="button" className="btn primary" onClick={importImages}>
              导入图片
            </button>
            <button type="button" className="btn" onClick={importVideo}>
              导入视频
            </button>
          </div>
        </div>
      )
    ) : video ? (
      <VideoStage
        path={video.path}
        payload={videoPayload}
        classes={classMap}
        showLabels={showLabels}
        seek={seek}
        onTime={setVideoTime}
        schemeLabel={scheme ? `${scheme.arch || scheme.label} · ${schemeMode(scheme)}` : undefined}
      />
    ) : (
      <div className="empty-state">
        <h2>导入视频开始检测</h2>
        <p>逐帧推理后可在画面上叠加检测框，播放时实时跟随。</p>
        <ol className="empty-steps">
          <li><span>1</span>导入视频</li>
          <li><span>2</span>选择模型并开始检测</li>
          <li><span>3</span>播放、筛选并导出</li>
        </ol>
        {scheme && (
          <div className="empty-model">
            当前模型 <strong>{scheme.arch || scheme.label}</strong> · {schemeMode(scheme)} ·{" "}
            <span className="mono">{basename(scheme.model)}</span>
          </div>
        )}
        <div className="empty-actions">
          <button type="button" className="btn primary" onClick={importVideo}>
            导入视频
          </button>
          <button type="button" className="btn" onClick={importImages}>
            导入图片
          </button>
        </div>
      </div>
    );

  return (
    <div className="app">
      <TopBar
        ready={ready}
        workerError={snapshot.error}
        mode={mode}
        onMode={setMode}
        schemeKey={schemeKey}
        onScheme={selectScheme}
        onPickCustomModel={() => setModelPickerOpen(true)}
        running={running}
        canRun={canRun}
        onRun={runDetection}
        onCancel={cancelJob}
        onImportImages={importImages}
        onImportVideo={importVideo}
        exportActions={exportActions}
        onOpenLog={openLog}
      />

      <div className="workspace">
        <FileList
          mode={mode}
          images={images}
          active={activeImage}
          counts={imageCounts}
          onSelect={(path) => {
            setMode("image");
            setActiveImage(path);
          }}
          onRemove={(path) => setImages((prev) => prev.filter((item) => item.path !== path))}
          onClear={() => {
            setImages([]);
            setActiveImage(null);
          }}
          video={video}
          videoFrames={videoPayload?.frames.length ?? null}
          videoSchemeLabel={videoPayload?.scheme ?? null}
        />

        <main className="stage-area">{stage}</main>

        <aside className="sidebar">
          <FilterPanel
            classes={classes}
            selected={selectedClasses}
            onToggle={toggleClass}
            onAll={() => setSelectedClasses(new Set(classes.map((item) => item.id)))}
            onNone={() => setSelectedClasses(new Set())}
            counts={classCounts}
            conf={conf}
            onConf={setConf}
            scheme={scheme}
            onResetConf={() => scheme && setConf(scheme.conf)}
            showLabels={showLabels}
            onShowLabels={setShowLabels}
          />
        </aside>
      </div>

      <ResultTable
        rows={tableRows}
        classes={classMap}
        open={resultsOpen}
        onToggle={() => setResultsOpen((value) => !value)}
        onLocate={locate}
        unitLabel={mode === "video" ? "当前帧" : ""}
        hasAnyResults={currentResults.length > 0}
        onResetFilters={resetFilters}
        stats={{
          classes,
          counts: classCounts,
          confidences: stats.confidences,
          times: stats.times,
          sampleLabel: stats.sampleLabel,
          sampleCount: stats.sampleCount,
          totalDets: stats.total,
          avgMs: stats.average,
        }}
      />

      <footer className="statusbar">
        <div className="status-left">
          {job ? (
            <>
              <span className="job-label">{job.label}</span>
              <span className="progress">
                <span
                  style={{
                    width: `${job.total ? Math.min(100, (job.done / job.total) * 100) : 6}%`,
                  }}
                />
              </span>
              <span className="mono">
                {job.done}/{job.total || "?"}
              </span>
              {job.lastMs != null && <span className="muted">最近 {job.lastMs.toFixed(0)} ms</span>}
              <button type="button" className="link" onClick={cancelJob}>
                取消
              </button>
            </>
          ) : (
            <>
              <span className="muted">{mode === "image" ? "图片模式" : "视频模式"}</span>
              <span className="status-sep">·</span>
              <span>{scheme ? `${scheme.arch || "模型"} · ${schemeMode(scheme)}` : "未选择模型"}</span>
              <span className="status-sep">·</span>
              <span>conf ≥ {conf.toFixed(2)}</span>
              <span className="status-sep">·</span>
              <span>筛选后 {tableRows.length} 个目标</span>
              {mode === "video" && <span className="muted">播放位置 {videoTime.toFixed(2)} s</span>}
            </>
          )}
        </div>
        <div className="status-right">
          {mode === "video" && video && (
            <label className="field inline">
              <span>抽帧步长</span>
              <select
                value={videoStep}
                onChange={(event) => setVideoStep(Number(event.target.value))}
                disabled={running}
              >
                {[1, 2, 5, 10].map((value) => (
                  <option key={value} value={value}>
                    {value} 帧
                  </option>
                ))}
              </select>
            </label>
          )}
          <span className="muted">推理下限 0.02</span>
        </div>
      </footer>

      {notice && (
        <div className={`toast ${notice.kind}`} onClick={() => setNotice(null)}>
          {notice.message}
        </div>
      )}

      {modelPickerOpen && (
        <ModelPickerDialog
          onCancel={() => setModelPickerOpen(false)}
          onSubmit={registerCustomModel}
        />
      )}

      {logOpen && (
        <div className="modal-backdrop" onClick={() => setLogOpen(false)}>
          <div className="modal" onClick={(event) => event.stopPropagation()}>
            <div className="modal-head">
              <span>worker 日志 · runs/ui/worker.log</span>
              <div className="modal-actions">
                <button type="button" className="btn ghost" onClick={restartWorker}>
                  重启 worker
                </button>
                <button type="button" className="btn ghost" onClick={() => setLogOpen(false)}>
                  关闭
                </button>
              </div>
            </div>
            {snapshot.error && <div className="modal-error">{snapshot.error}</div>}
            <pre className="log">{logText || "（空）"}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
