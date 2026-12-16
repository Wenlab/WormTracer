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

## 处理规则

1. 调用 IRAnalyze 的 `preprocess_frame` 和 `process_frame`，默认阈值 5。几何质量异常、跟踪分数达到报警阈值、行为无效或缺失中心线时交给 WormTracer。其余帧只进行弧长重采样和定向。
2. 二值前景由 IRAnalyze 提供，按原轮廓选取连通域并保留孔洞。面积异常时缩至 70% 重试，重新放大后要求覆盖原前景超过 80% 且面积增加超过 8%。目标丢失时先清除轮廓依赖重新检测，再按需在 60% 尺度取最大前景。前景仍小于正常面积中位数的 70% 时再试 50%。
3. 以质量完整、无报警、远离边缘、体长在组内参考中位数 80%–120% 的 IR 结果提供上下文。在异常段两端各取最近一帧并固定姿态，首尾缺一侧时用另一侧。完全缺少上下文或前景时保留行并标记 missing。重新捕获后复检合格的 IR 姿态可提供初值。
4. 用 WormTracer 的 `Model` 和 `train3` 在半分辨率上拟合。长段先比较端点方向，再用重叠窗口逐帧拟合。明显缩短的长段再试另一组展开角，仅当长度异常减少、掩膜覆盖和最大帧间位移均通过比较时采用。短时前景丢失用两侧 IR 中心线估计质心初值。
5. 先用 `flip_check` 按相邻曲线全身对应点的均方距离统一方向，再按端点离画面中心更近的帧数投票。将端点距离至少为弧长 50%、弧长在参考值 80%–120% 的帧视为舒展。若前后舒展帧指向相反，在两者间优先找涉及 WT 且反转额外代价最小的位置，校正后续整段方向。
