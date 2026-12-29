# 用 IRAnalyze 和 WormTracer 19.5 离线提取中心线

在 WormTracer 根目录下运行。第一步使用相邻 IRAnalyze 仓库的 Pixi 环境，第二步使用本机 WormTracer 的 PyTorch 环境。两步通过磁盘上的逐帧结果衔接。第二步直接导入本仓库的 `WormTracer19_5/WormTracer/functions.py`，所需包见 `WormTracer19_5/setup.py` 和 SciPy。

```powershell
$images = 'F:\Yukun-Cheng\data\20261124'
$result = 'D:\data\WormTracer_results\20261124_ir_wt_new'
pixi run --as-is --manifest-path ..\IRAnalyze\pixi.toml python -m offline.ir_pass $images $result --workers 7
pixi run --as-is python -m offline.repair $result
```

两步均可追加 `--worms w1 w3`。第一步默认按组串行，`--workers` 只并行不同记录，同一记录内按 TIFF 文件名顺序维护跟踪状态。每次初筛使用新的输出目录。第二步可重复执行，输入和上下文匹配的异常段会复用已有拟合，再统一定向并导出。调整拟合参数后请使用新的结果目录。用 `pixi run --as-is python -m unittest offline.test_offline -v` 检查分流、上下文和方向规则。

## 读取结果

根目录的 `summary.csv` 给出每组文件的相对路径和质量统计。各组保留 `w*/session_*/image_*` 层级。

```python
from pathlib import Path
import numpy as np

root = Path(r"D:\data\WormTracer_results\20261124_ir_wt")
path = next(root.glob("w1/session_*/image_*/centerlines.npz"))
with np.load(path) as data:
    points = data["points"]       # (帧数, 100, 2)，原图像素 (x, y)
    head = points[:, 0]
    tail = points[:, -1]
    review = data["review"]       # 布尔数组
    filenames = data["filenames"]
```

- `centerlines.npz` 还存有按弧长重采样的初判 `ir_points`、相机编号 `block_id`、最终来源 `source`、异常原因 `ir_reason` 及方向标记。每张 TIFF 占一行，相机跳号按原样保留。
- `quality.csv` 的 `index` 从 0 起算，`context_left` 和 `context_right` 是拟合所用可靠帧的序号，缺少时为 -1。`mask` 区分原尺寸 IR、缩放重试 scaled_IR 和重新捕获 new_IR。
- `review` 列记录近边、越界、掩膜内点比例低于 90%、长度偏离参考值超过 20%、相邻帧平均对应点位移超过 30 px、方向切换、舒展时头端未更近或缺失。多个原因可同时出现。强卷曲和局部过曝时，重叠路径和端点仍需结合原图复核。
- `summary.json` 记录各组初次方向投票、校正帧数和逐项质量统计。`ir/` 保存初判、掩膜和 IR 参数，`wt/` 保存各异常段的拟合，文件名区间左闭右开。

## 在浏览器里手动校正

双击仓库根目录的 `CenterlineEditor.cmd`，或在该目录运行 `pixi run --as-is python -m offline.editor --open`。默认读取 `D:\data\WormTracer_results\20261124_ir_wt_smoothed` 和 `F:\Yukun-Cheng\data\20261124`，通过 `filenames` 匹配 TIFF。使用其他批次时可传入 `--results`、`--images`、`--output` 和 `--port`。服务仅监听本机，按 Ctrl+C 退出。

- 选择记录，点击变化率峰值或输入帧号跳转。变化率沿用 `step_px`，即相邻帧对应点的平均位移。滚轮缩放时间轴，Shift + 滚轮平移。拖动选区或输入起止帧后点击“删除选区”，两端都包含在内。
- 单击时间轴移动光标并保留选区，Esc 清除选区。按 Shift + ← / → 时，若光标在选区外，同侧边界直接移到光标处。在边界上时，两个方向键都逐帧微调当前边界。在内部时，← 调左界，→ 调右界。没有选区时从当前帧开始选择。
- 按 Del 立即删除选区内的中心线，没有选区时删除当前帧。按钮和快捷键都直接生效，Ctrl + Z 可整次撤销，Ctrl + Y 重做。
- 拖动曲线进行调整，也可整条平移、翻转头尾或从头到尾重画。图像上滚轮缩放，按住右键平移视野。左右方向键逐帧移动，A 后退 10 帧，D 前进 10 帧。
- 空格播放或暂停。播放速度框可输入任意正数（帧/秒），支持小数和播放中调速。时间轴按设定速度推进，预览每秒最多加载 30 张图像。读取较慢时自动跳过已错过的帧，暂停后仍可逐帧查看。
- 空帧用虚线预览之前最近的有效中心线。浏览、跳帧和缩放均保留空帧。调整或点击“应用初始线”才会写入结果。如果之前所有帧都为空，可直接重画。

校正自动保存到结果目录同级的 `20261124_ir_wt_smoothed_manual\w*\session_*\image_*\corrections.sqlite3`，重启后仍可撤销和重做。“导出 NPZ”在同一校正目录生成当前记录的 `centerlines.npz` 快照。后续有修改时再次导出可更新快照。

导出保留原帧序和文件名。`points` 为校正后的坐标，`valid` 表示有结果，`manual` 表示做过人工编辑或删除。人工校正帧的 `source` 为 `manual`，空帧为 `missing` 且坐标为 NaN。`step_px` 随校正重算，遇到缺帧时留空。界面“原始待复核”显示初次提取的标记，导出时另将缺帧标为待复核。原 `quality.csv` 和方向投票记录描述自动提取阶段。

## 处理规则

1. 调用 IRAnalyze 的 `preprocess_frame` 和 `process_frame`，默认阈值 5。几何质量异常、跟踪分数达到报警阈值、行为无效或缺失中心线时交给 WormTracer。其余帧只进行弧长重采样和定向。
2. 二值前景由 IRAnalyze 提供，按原轮廓选取连通域并保留孔洞。面积异常时缩至 70% 重试，重新放大后要求覆盖原前景超过 80% 且面积增加超过 8%。目标丢失时先清除轮廓依赖重新检测，再按需在 60% 尺度取最大前景。前景仍小于正常面积中位数的 70% 时再试 50%。
3. 以质量完整、无报警、远离边缘、体长在组内参考中位数 80%–120% 的 IR 结果提供上下文。在异常段两端各取最近一帧并固定姿态，首尾缺一侧时用另一侧。完全缺少上下文或前景时保留行并标记 missing。重新捕获后复检合格的 IR 姿态可提供初值。
4. 用 WormTracer 的 `Model` 和 `train3` 在半分辨率上拟合。长段先比较端点方向，再用重叠窗口逐帧拟合。明显缩短的长段再试另一组展开角，仅当长度异常减少、掩膜覆盖和最大帧间位移均通过比较时采用。短时前景丢失用两侧 IR 中心线估计质心初值。
5. 先用 `flip_check` 按相邻曲线全身对应点的均方距离统一方向，再按端点离画面中心更近的帧数投票。将端点距离至少为弧长 50%、弧长在参考值 80%–120% 的帧视为舒展。若前后舒展帧指向相反，在两者间优先找涉及 WT 且反转额外代价最小的位置，校正后续整段方向。
