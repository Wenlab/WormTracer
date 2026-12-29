# WormTracer 本地运行说明

仓库：https://github.com/yuichiiino1/WormTracer

使用 `WormTracer19_5`。新增的 pixi 环境和运行脚本位于仓库根目录与 `demo/`，不修改上游算法代码。

## 运行

在 PowerShell 中：

```powershell
cd D:\code\wenlab\WormTracer
pixi install --locked
pixi run demo
```

环境为 Windows、Python 3.11、PyTorch 2.7.1 + CUDA 12.8，并安装 ffmpeg 以导出视频。`pixi.lock` 固定实际依赖版本；本机 RTX 5080 可使用此 CUDA 构建。没有 CUDA 时，上游会自动切换到 CPU，速度会降低。

下载缓存可放在 D 盘：

```powershell
$env:PIXI_CACHE_DIR = 'D:\data\pixi-cache'
pixi install --locked
```

脚本自动从 `Sample Images/WT_binary_multipage_tiff.zip` 解压真实 TIFF，过滤 macOS 元数据，以官方 Notebook 的主要参数调用 `WormTracer.wt.run`。处理全部帧，空间缩放为 0.4，每帧中线 100 点，epoch_plus=1500；时区设为 UTC+8。使用无窗口绘图，固定随机种子，并限制 CPU 线程数。首次运行会解压数据；再次运行会创建递增编号的输出目录。

配置文件：`demo/config.yaml`。直接使用自己的二值化图像序列或多页 TIFF：

```powershell
pixi run python -c "from WormTracer import wt; wt.run('demo/config.yaml', r'D:\data\my_binary.tif', r'D:\data\worm_results')"
```

## 它做了什么

这是线虫姿态/身体中线提取工具，输入是已经二值化的单条线虫连续图像，而非直接对任意原始视频进行检测和多目标跟踪。

1. 清理背景与小连通区域，骨架化得到初始中线，并估计身体宽度。
2. 用参数化身体模型重建图像，将时间序列分成简单姿态与复杂姿态区段。
3. 使用 PyTorch 和 Adam 联合优化连续帧，损失包含图像重建、时间连续性、中线平滑度、体长变化和身体中心位置约束。
4. 先拟合简单区段，再处理复杂区段，比较不同方向候选，并对高损失区段尝试重新优化。
5. 根据身体曲率的振幅或频率启发式判别头尾，导出中线坐标和叠加图。

它的主要价值是利用邻近时刻的信息减少严重弯曲、自接触姿态带来的中线歧义。这里的“训练”是针对输入序列优化身体模型，不需要先标注训练集或下载预训练网络。

## 输出与检查

- `demo/results/WT_binary_output_N/`：中线 x/y CSV、反向头尾坐标 CSV、叠加 PNG 序列/MP4/多页 TIFF、损失 CSV/图、参数和日志。
- CSV 行对应帧，列对应从头到尾的 100 个中线点；保存坐标已还原到输入图像的像素尺度。
- `demo/preview.png`：六个时间点的中线预览；绿色点是估计的头端。
- `demo/run_summary.json`：当前运行的设备、耗时、输入输出维度和验证结果。
- `demo/console.log`：本次执行时保存的控制台日志（普通 `pixi run demo` 默认直接输出到终端）。

脚本会验证坐标形状、有限性和图像边界，以及 PNG、TIFF、MP4 的帧数。此检查证明完整流程可以执行并输出有效格式数据；样本没有逐帧人工中线真值，因此没有测量姿态精度。头尾仍可能需要人工检查，可用 `_x_rev.csv`/`_y_rev.csv` 修正方向。实际数据的二值化质量很关键，尤其是自接触和头尾细部。

## 本次实测

完整的 1,500 帧（255×221 像素）已成功执行。结果坐标为 1,500×100；PNG、MP4、多页 TIFF 均为 1,500 帧。实际耗时和 GPU 信息见同目录的 run_summary.json。所有脚本内验证均已通过。
