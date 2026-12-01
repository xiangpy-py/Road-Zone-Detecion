# 自测题

先自己写答案，再展开对照。答案给的是判据，不是唯一措辞。

## 1. 一张 1280×720 的图送进 `letterbox(..., 640)`，`ratio`、`new_w`、`new_h`、`left`、`top` 各是多少？

<details>
<summary>答案</summary>

`ratio = min(640/720, 640/1280) = min(0.8889, 0.5) = 0.5`；`new_w = 640`，`new_h = 360`；`dw = 0`，`dh = 140`；`left = 0`，`top = 140`。上下各填 140，内容占 640×360。

</details>

## 2. 为什么 letterbox 要填灰边，而不是直接 resize 成正方形？

<details>
<summary>答案</summary>

直接 resize 会改变宽高比，目标形状失真，模型学到的尺度先验被破坏。灰边保持等比缩放，代价是输入里有一部分是无效像素，有效分辨率变低。灰色 114 是 Ultralytics 训练时的约定，换成黑色也能跑，但和训练分布不一致。

</details>

## 3. `decode` 怎么区分“带 NMS 的 (N,6)”和“原始 (4+nc, anchors)”？这个判别有什么边界情况？

<details>
<summary>答案</summary>

`out.shape[0] <= 1000 and out.shape[1] == 6` 时按 `(N,6)` 处理，否则转置后按原始输出处理。边界情况：如果原始输出的 anchor 数恰好是 6，`(4+nc, 6)` 会被误判成 `(N,6)`。真模型有几千个 anchor，不会遇到；假 session 或极小模型可能撞上。更稳的做法是看模型元数据或维度大小关系，而不是只看列数。

</details>

## 4. NMS 为什么按类别分开做？如果去掉类别判断会怎样？

<details>
<summary>答案</summary>

不同类别的框即使重合也可能都是真目标（比如锥和桶挨在一起）。去掉类别判断后，分数低的类会被分数高的类抑制，稀有类召回下降。代价是同一目标被误分成两类时会留两个框，这要靠分类质量解决，不是 NMS 的职责。

</details>

## 5. 分块推理时，块内坐标怎么还原到原图？为什么要加偏移再做 NMS？

<details>
<summary>答案</summary>

先按块内 letterbox 参数还原：`(x1 - left) / ratio`，再加上块左上角在原图的偏移 `(x, y)`，最后裁剪到图像范围。所有块的框放在一起做一次全局 NMS，跨块的重复框才会合并。如果每块各自 NMS，跨块重复无法处理。

</details>

## 6. 块边界上的目标为什么可能留下细条框？现有代码怎么处理？

<details>
<summary>答案</summary>

目标被块边界截断，模型可能只看到一部分，输出一个很扁或很窄的框。它和完整框的 IoU 很低，NMS 不会合并。现有代码没有专门处理，实验 03 的早期版本就多出过一个 1 像素高的框。常见做法是丢弃贴块边且面积异常的框，或者对边界区域单独再推理；两者都要小心不要误删图像最外圈的真实目标。

</details>

## 7. `prepare.py` 为什么按 `(city, vid_id, seq_id)` 整组切 dev，而不是随机抽图？

<details>
<summary>答案</summary>

同一段视频的相邻帧高度相似。随机抽图会让几乎相同的帧同时进 train 和 dev，dev 指标虚高，无法反映对新场景的泛化。按组切保证 dev 的场景在 train 里没出现过。`pghXX` 自采集图没有视频信息，只能按单图处理，这是已知瑕疵。

</details>

## 8. COCO 的 `[x, y, w, h]` 怎么转成 YOLO 标签？边界怎么处理？

<details>
<summary>答案</summary>

先算 `x1 = max(0, x)`、`y1 = max(0, y)`、`x2 = min(W, x+w)`、`y2 = min(H, y+h)`；裁掉宽或高小于 1 px 的框；再算 `cx=(x1+x2)/2/W`、`cy=(y1+y2)/2/H`、`w=(x2-x1)/W`、`h=(y2-y1)/H`，写入 `cls cx cy w h`。不写标签的区域在 YOLO 里当背景。

</details>

## 9. 为什么导出 ONNX 时不带 NMS？代价是什么？

<details>
<summary>答案</summary>

后处理放在 `engine.py`，评测和桌面端共用同一份解码、NMS、坐标还原，阈值和 IoU 可以在运行时调，不用重新导出。代价是必须自己保证 letterbox/解码和训练一致，任何一处错都会悄悄掉点，所以需要 `export.py` 的一致性校验。带 NMS 导出则把阈值焊死在模型里。

</details>

## 10. AP 和固定阈值下的 P/R/F1，回答的问题有什么不同？

<details>
<summary>答案</summary>

AP 对所有置信度排序积分，衡量排序质量，不需要先选阈值；P/R/F1 依赖一个固定阈值，衡量业务部署时的表现。AP 高不代表某个阈值下 F1 高（可能排序好但分数整体偏移）。报告里两组都要给，并写清阈值。

</details>

## 11. worker 为什么把 `sys.stdout` 换成 stderr？取消是怎么做到“推理中还能响应”的？

<details>
<summary>答案</summary>

stdout 是 NDJSON 协议通道，任何库里的 `print` 混进去都会破坏协议；日志统一走 stderr，Rust 把它重定向到 `worker.log`。取消靠独立的 stdin 读线程：读线程随时解析请求，`cancel` 直接设置 `cancel_event`（或记录目标 id），推理主循环在每张图/每帧的检查点看到事件就抛 `Cancelled`，清理后回 `done(cancelled=True)`，进程继续可用。

</details>

## 12. Rust 的 `generation` 和 `busy` 各防什么？

<details>
<summary>答案</summary>

`generation` 防旧进程的读线程污染新进程：重启时代次加一，旧线程读到 EOF 后先比较代次，不匹配就直接退出，不会清掉新进程的 `ready` 或发错误的 `worker-error`。`busy` 防并发任务：同一时间只允许一个推理/导出任务，命令层在发送前 claim，`done`/`error` 时释放，发送失败也会释放，避免界面永远转圈。

</details>

## 13. 为什么拖阈值滑杆不重新推理？代价是什么？

<details>
<summary>答案</summary>

worker 以 `DETECT_FLOOR=0.02` 返回所有低分框，前端 `allow()` 只做过滤和重绘，所以滑杆是纯前端计算，零延迟。代价是结果 JSON 更大、缓存更占内存；如果下限抬高，用户拖到更低阈值时就没数据。导出时要把当前阈值传给 worker，保证导出和屏幕一致。

</details>

## 14. 前端的结果缓存键为什么是 `(方案, 文件)`，不是只有文件？

<details>
<summary>答案</summary>

不同方案的框不同（模型、imgsz、分块、阈值都不同）。只用文件做键，切方案会拿到上一个方案的结果。用 `scheme|file` 做键，切方案重新推理、切回来直接命中，互不污染。

</details>
