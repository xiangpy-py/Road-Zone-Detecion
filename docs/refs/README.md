# 道路施工路障检测 — 参考文献与资料

下载日期：2026-11-30。目录内 19 篇 PDF、1 篇已撤回论文（单独存放）、3 份工程文档，以及 `references.bib`。

## 核心必读

| 文件 | 出处 | 用途 |
|---|---|---|
| `2024_ROADWork_arXiv2406.07661.pdf` | ICCV 2025 | 数据集与基准；9,650 图、4,375 视频、18 城、15 类；论文明确说开放词汇方法失败、微调检测器 +32.2 AP |
| `2024_YOLO-World_arXiv2401.17270.pdf` | CVPR 2024 | 零样本方案 S1 的模型来源，RepVL-PAN + 区域文本对比损失 |
| `2022_SAHI_arXiv2202.06934.pdf` | ICIP 2022 | 分块推理 S3 的依据：重叠切片、坐标还原、NMS 合并 |
| `2014_COCO_arXiv1405.0312.pdf` | ECCV 2014 | AP@0.5、AP_small/medium/large 的评测口径 |

## 小目标、遮挡与光照

| 文件 | 出处 | 用途 |
|---|---|---|
| `2023_SmallObjectDetection_Survey_arXiv2207.14096.pdf` | TPAMI 2023 | 小目标综述 + SODA-D/SODA-A 基准，写动机用 |
| `2025_SmallObjectDetection_Survey_arXiv2503.20516.pdf` | Intell. Syst. Appl. 2025 | 更新的小目标综述，挑战、数据增强、多尺度融合 |
| `2026_ROI-Gated-SAHI_arXiv2608.23923.pdf` | arXiv 2026 预印本 | 降低分块计算量；注意其静态门控实验反而更慢、mAP 更低 |
| `2021_LowLightDetection_arXiv2107.14382.pdf` | arXiv 2021 | 低光照下“先增强再检测”与“检测端增强”两条路线 |
| `2021_LowLightEnhancement_Survey_arXiv2104.10729.pdf` | TPAMI 2021 | 低光照增强综述，夜间/逆光分析背景 |
| `2020_CompositionalNets_arXiv2005.11643.pdf` | CVPR 2020 | 遮挡目标检测的理论参考；实际分析优先用 ROADWork 自带的 `occluded` 属性 |

## 同类数据集与系统

| 文件 | 出处 | 用途 |
|---|---|---|
| `2022_TraCon_arXiv2205.11830.pdf` | arXiv 2022 | 交通锥专用数据集，YOLOv5 基线；数据量小、缺天气/光照变化 |
| `2025_TraCone-YOLO_GDUT.pdf` | 广东工业大学学报 2025 | 中文轻量化交通锥检测，mAP 92.6%，专门做了天气/光照增强 |
| `2025_YOLOv8s-MTAM_Sensors.pdf` | Sensors 2025 | 施工区 YOLOv8s 检测，自建 34,240 图，mAP@0.5 90.77% |
| `2025_YOLOE_arXiv2503.07465.pdf` | ICCV 2025 | 实时开放词汇检测，可作为零样本基线的可选升级 |
| `2026_RZDG_arXiv2607.04330.pdf` | IEEE IV 2025 | 施工区检测 + 地理定位，多模态数据集 |
| `2026_RoadworkDetection_YOLO-LiDAR_arXiv2604.02282.pdf` | arXiv 2026 预印本 | YOLO + LiDAR 的实时施工区检测系统 |
| `2026_AustrianRoadworkViews_Data.pdf` | Data 2026 | 奥地利高速施工数据集，1,812 图，锥/警示柱/标志，RF-DETR 基线 mAP50 93.5 |
| `2026_WorkZone3D_WACV.pdf` | WACV 2026 | 3D 施工区多模态数据集，扩展阅读 |

## 中文文献

| 文件 | 出处 | 用途 |
|---|---|---|
| `2025_TrafficYOLO_Review_ZJU.pdf` | 浙江大学学报(工学版) 2025 | 交通目标 YOLO 检测综述，写引言/国内外现状 |
| `2025_TraCone-YOLO_GDUT.pdf` | 广东工业大学学报 2025 | 交通锥检测的中文同类工作 |

## 工程文档

- `engineering/ultralytics_yolo-world.md` — YOLO-World 的 Ultralytics 用法、`set_classes`、训练/验证/导出。
- `engineering/ultralytics_yolo11.md` — YOLO11 模型与训练参数。
- `engineering/sahi_README.md` — SAHI 官方仓库说明，切片与合并逻辑。

## 权限与状态说明

- **RoSA（ECCV 2024 Workshops）**：Springer/ACM 均为闭源，Semantic Scholar 标记 `CLOSED`，没有合法公开 PDF。已在 `references.bib` 中保留条目（DOI `10.1007/978-3-031-91767-7_22`），需要全文只能走学校图书馆。
- **ASAHI（arXiv 2604.19233）**：arXiv 已标注 withdrawn，PDF 放在 `withdrawn/`，不建议在报告中引用。
- **Austrian Highway Roadwork Views**：首次下载被截断，已用 wget 重新下载完整 52 MB 版本并校验。
- **2026 年标注“预印本”的条目**：未经过同行评审，报告里引用时注明。
- **YOLOv8s-MTAM 的 90.77%**：自建 34,240 图数据集，不能和 ROADWork 上的数字直接比较。

## 引用

`references.bib` 共 22 条（14 篇 arXiv + 6 篇期刊/会议 + 2 份 Ultralytics 文档）。中文条目是 UTF-8，LaTeX 里建议用 `biber` + `biblatex`；用传统 `bibtex` 可能需要把中文题目转成拼音或加 `\usepackage{CJKutf8}`。

## 与项目模块的对应

- 数据与类别映射：ROADWork、Austrian、TraCon、RoSA。
- 模型与训练：YOLO-World、YOLOE、YOLOv8s-MTAM、TraCone-YOLO。
- 小目标与分块：SAHI、ROI-Gated SAHI、两篇 SOD 综述。
- 遮挡与光照：ROADWork `occluded` 属性、CompositionalNets、两篇低光照论文。
- 评测：COCO + pycocotools。
- 相关工作：RZDG、Roadwork YOLO+LiDAR、WorkZone3D。
