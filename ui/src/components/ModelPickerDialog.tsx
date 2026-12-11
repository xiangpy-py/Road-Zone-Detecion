import { useState } from "react";
import { api, basename } from "../api";
import type { CustomModelParams } from "../types";

interface Props {
  onCancel: () => void;
  onSubmit: (params: CustomModelParams) => void;
}

export function ModelPickerDialog({ onCancel, onSubmit }: Props) {
  const [path, setPath] = useState("");
  const [tiled, setTiled] = useState(false);
  const [imgsz, setImgsz] = useState(640);
  const [tile, setTile] = useState(960);
  const [overlap, setOverlap] = useState(0.1);
  const [fullPass, setFullPass] = useState(true);
  const [conf, setConf] = useState(0.25);
  const [maxDet, setMaxDet] = useState(300);
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pick = async () => {
    setError(null);
    setPicking(true);
    try {
      const selected = await api.pickModel();
      if (selected) setPath(selected);
    } catch (err) {
      setError(String(err));
    } finally {
      setPicking(false);
    }
  };

  const submit = () => {
    if (!path) {
      setError("请先选择一个 ONNX 模型文件");
      return;
    }
    onSubmit({
      path,
      imgsz,
      tile: tiled ? tile : null,
      overlap: tiled ? overlap : 0.2,
      full_pass: tiled ? fullPass : false,
      conf,
      max_det: maxDet,
      nms_iou: 0.7,
    });
  };

  return (
    <div className="modal-backdrop" onClick={onCancel}>
      <div className="modal model-picker" onClick={(event) => event.stopPropagation()}>
        <div className="modal-head">
          <span>自定义模型 · 选择本地 ONNX 文件</span>
          <div className="modal-actions">
            <button type="button" className="btn ghost" onClick={onCancel}>
              取消
            </button>
            <button
              type="button"
              className="btn primary"
              onClick={submit}
              disabled={picking || !path}
            >
              加载模型
            </button>
          </div>
        </div>

        <div className="model-picker-body">
          <div className="model-picker-file">
            <button type="button" className="btn" onClick={pick} disabled={picking}>
              选择 ONNX 文件
            </button>
            <span className={`mono model-picker-path ${path ? "" : "muted"}`}>
              {path ? `${basename(path)}（${path}）` : "未选择文件"}
            </span>
          </div>
          <p className="model-picker-hint">
            模型文件可以放在任意位置，不要求放在仓库 models/ 目录。加载时会校验文件并自动读取输入尺寸；
            只有输入为动态尺寸的模型才需要手动填写 imgsz。
          </p>

          <div className="model-picker-grid">
            <label className="field">
              <span>推理方式</span>
              <select value={tiled ? "tiled" : "whole"} onChange={(e) => setTiled(e.target.value === "tiled")}>
                <option value="whole">整图推理</option>
                <option value="tiled">分块推理（小目标更多）</option>
              </select>
            </label>
            <label className="field">
              <span>输入尺寸 imgsz</span>
              <input
                type="number"
                min={32}
                step={32}
                value={imgsz}
                onChange={(e) => setImgsz(Number(e.target.value))}
              />
            </label>
            {tiled && (
              <>
                <label className="field">
                  <span>分块尺寸 tile</span>
                  <input
                    type="number"
                    min={32}
                    step={32}
                    value={tile}
                    onChange={(e) => setTile(Number(e.target.value))}
                  />
                </label>
                <label className="field">
                  <span>分块重叠 overlap</span>
                  <input
                    type="number"
                    min={0}
                    max={0.5}
                    step={0.05}
                    value={overlap}
                    onChange={(e) => setOverlap(Number(e.target.value))}
                  />
                </label>
                <label className="switch-row">
                  <input
                    type="checkbox"
                    checked={fullPass}
                    onChange={(e) => setFullPass(e.target.checked)}
                  />
                  <span>分块之外补一次整图推理（full_pass）</span>
                </label>
              </>
            )}
            <label className="field">
              <span>置信度阈值 conf</span>
              <input
                type="number"
                min={0.02}
                max={1}
                step={0.05}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
              />
            </label>
            <label className="field">
              <span>max_det</span>
              <input
                type="number"
                min={1}
                step={100}
                value={maxDet}
                onChange={(e) => setMaxDet(Number(e.target.value))}
              />
            </label>
          </div>

          {error && <div className="modal-error">{error}</div>}
        </div>
      </div>
    </div>
  );
}
