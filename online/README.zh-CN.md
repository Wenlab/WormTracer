# 在线提取单条线虫的中心线

在 WormTracer 根目录运行。使用同级 IRAnalyze 仓库的 Pixi 环境，需包含 `ir_analysis/spatial_smoothing.py`。用到 OpenCV、NumPy、SciPy、scikit-image、skan 和 Numba。计算在 CPU 上完成。

## 接入图像流

```python
import cv2
from online.tracker import OnlineTracker

cv2.setNumThreads(1)  # 本机测量时的设置，影响整个进程
OnlineTracker.warmup()
tracker = OnlineTracker()

def on_frame(gray):
    result = tracker.update(gray)
    if result.source == "missing":
        return None
    return result.points, result.review
```

每个相机流使用一个实例，按采集顺序单线程调用。同一帧只调用一次。输入为二维 uint8 灰度图，默认二值化阈值 5。已有前景时可直接调用 `tracker.update_mask(mask)`，支持 bool、0/1 或 0/255 的二维 uint8 掩膜。灰度入口在前景过小时还会按不同尺度重新二值化。

`warmup()` 在独立实例上使用合成图像，先触发骨架和轮廓拟合的编译及缓存加载。建议在开始采集前执行一次。切换记录时调用 `tracker.reset()`，图像尺寸改变时自动重置。

| 字段 | 含义 |
| --- | --- |
| `points` | 原图像素坐标，形状为 (100, 2)，float32，每行 (x, y)，从头到尾。每帧返回独立数组 |
| `source` | `WT-refine` 为当前骨架初始化的 WormTracer 拟合，`WT` 为卷曲或低质量骨架时的拟合，`IR` 为混合模式中的平滑骨架，`missing` 时全部点为 NaN |
| `coverage` | 100 个点中落在当前前景内的比例 |
| `review` | 需要复核的情况包括从卷曲姿态初始化、紧密卷曲或端点有多个候选、位置突变、方向可疑、贴边、覆盖率低或丢失 |

## 单帧算法

1. 复用 IRAnalyze 的背景扣除和二值化。取最大连通域，保留孔洞，在局部图上做轮廓平滑、骨架路径选择、弧长采样和空间平滑。多分支时结合画面中心和上次端点的位置判断。
2. 默认每帧使用 WormTracer 19.5 的轮廓模型拟合当前前景。骨架可靠时由它初始化，最多迭代 4 次。存在孔洞或骨架长度异常时，按质心位移平移过去的姿态，最多迭代 7 次。若首次输入时已经卷曲，则尝试用骨架闭环初始化。连续缺失 3 帧后清除位置，保留当前记录的体长和面积估计。
3. 用 99 个等长线段建模，在线段中点放置半径渐变的圆盘。固定宽度曲线的形状参数 gamma 和 delta 为 0，拟合整体半径、体长、方向角和位置。仅渲染局部像素，按贡献最大的圆盘累积解析导数，用 Gauss–Newton 法求解。正则项包括空间转角、与初值的差异、体长及前段位置。端点靠近时尝试沿虫体向前或向后移动，遗漏可见分支时尝试重接端点，再按图像拟合代价和位移选择。
4. 依据本机载物台保持虫体前部靠近画面中心的特点定向。舒展时靠近中心的一端作为头。弯曲时新骨架按前一条线的全身对应点距离定向，结合颈部位置修正。由历史姿态开始的拟合继承方向。两端重叠或首帧已经自交时仍可能出现局部错位或反向。
5. 状态仅包括最近一次成功的姿态和质心、历史体长和面积估计、图像尺寸及连续缺失数。调用返回时该帧结果已经确定。可用 `OnlineTracker(fit_all=False)` 在骨架可靠时直接输出 IRAnalyze 平滑结果，复杂帧仍执行模型拟合。

## 逐帧回放和计时

```powershell
$images = Read-Host '输入包含 TIFF 的 image_* 文件夹路径'
pixi run --as-is --manifest-path ..\IRAnalyze\pixi.toml python -m online.benchmark $images .\w1_online.npz --start 11601 --count 1200
pixi run --as-is --manifest-path ..\IRAnalyze\pixi.toml python -m unittest -v online.test_tracker
```

回放按 TIFF 文件名排序，从零起算，输出路径使用新文件。省略 `--count` 时处理到末帧。可追加 `--hybrid` 启用混合模式。可追加 `--reference` 和同一记录完整的离线 `centerlines.npz` 路径，所有在线结果产生后才读取参考，校验文件名并比较。

NPZ 包含 `filenames`、上述四个结果字段、起始索引 `start`、一次性 `warmup_ms` 和逐帧的 `read_ms`、`compute_ms`。计算计时从灰度图进入 `update` 开始，到该帧结果返回为止。加上读取和解码耗时可得到逐帧回放耗时。文件名枚举、参考对照、写盘与显示在计时之外。

提供参考时，`direct_px` 为按头尾顺序一一对应的平均欧氏距离。`shape_px` 取正向和反向平均点距的较小值，反向更小时 `reversed` 为真。缺失帧距离为 NaN。与离线自动结果的差异反映两种方法的一致性，绝对精度需要人工标注判断。
