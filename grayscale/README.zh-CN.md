# WormTracer 自适应灰度模板扩展

这是针对 `D:\data\20260824\w5\session_20260824_182149\image_20260824_182329` 的实验实现。
不修改原始 TIFF、IRAnalyze 或 WormTracer19_5 上游文件。

## 算法

1. 复用已经完成的全程 WormTracer19.5 二值结果，作为所有条件共同的初始化。
   来源：`D:\data\WormTracer_results\w5_20260824_182329`，阈值5、空间0.5、时间间隔3，包含其插值回原始帧的结果。
   输入标识、二值预处理抽查及初始化文件 SHA256 在缓存阶段验证。
2. 在完整可见、拓扑简单、无自接触、长度合理的帧上接受二值中线。
   额外筛选局部急弯和头尾距离；这些帧的中线不进行灰度优化。
3. 对每一帧保留正序、反序两个候选，使用颈部到画面中心的距离、头/颈运动和整条中线对应关系进行两状态Viterbi定向。
   颈部比例按两个方向中的较近候选在可靠帧上校准，当前数据为14%。这是操作性定位，不是解剖标注。
   方向决策在模板更新之前完成；状态切换附近和证据不足处标为HEAD_AMBIGUOUS，不更新模板，视频两端用琥珀色标出而不宣称哪端是头。
4. 将灰度图沿中线法向拉直为 `100 × 49` 的有符号横向模板。
   半径剖面来自可靠帧的二值距离变换；49列覆盖正负1.6倍局部半径。
   仅可靠帧更新模板：EMA alpha=0.03，前期平均，更新差值限制在±0.2（灰度归一化到0–1）。
   第i帧使用的快照严格早于i；第i帧若可靠，则在快照之后更新。困难帧冻结模板。
5. 困难帧按每块32帧联合优化。每帧均参与，无额外时间抽样或插值。
   保留原始362×368坐标，在每帧768个固定图像像素上计算可微灰度重建。
   像素覆盖虫体内部、边界和局部背景；各条件使用同一采样。
   中线采用等长段链：中心、99个方向角及受限段长为优化变量。
   根据每个图像像素到最近线段的投影得到身体坐标，用grid_sample读取模板灰度。
   自接触采用两个非相邻身体分支的亮包络近似，并不推断真实上下层顺序。
6. 损失为鲁棒灰度误差、弱二值轮廓误差、角度时间连续性、空间平滑、长度连续性、初始姿态和弱颈部位置先验。
   原图饱和像素的灰度损失降权，保留轮廓约束；不会声称恢复已饱和的内部细节。
   Adam学习率0.025，最多100次迭代，使用最低目标值的姿态；块之间用上一帧固定姿态作重叠锚点。
7. 最终验收不允许灰度细化推翻明确的颈部身份：若非歧义帧的指定颈部比反向候选远30px以上、反向候选又在中心30px内，则拒绝该帧灰度姿态，回退到定向后的二值姿态并记录GRAY_HEAD_PRIOR_REJECTED。

这是“原版二值初始化 + 自适应灰度可微渲染细化”的混合版本。
灰度细化重新实现了块优化，未沿用原版的双端退火和多初值重试；其初始化仍来自允许未来帧的原版离线优化。
几何质量门限和颈部位置允许由全程标定，外观模板不使用未来帧。

## 四种条件

| 名称 | 图像输入 |
|---|---|
| raw | 原始8位灰度，无Top-hat、阈值或Sobel预处理 |
| tophat2 | IRAnalyze的高斯平滑背景估计→开运算→原图减背景→5×5中值；≤2归零，其余保留灰度 |
| tophat5 | 同上，≤5归零 |
| tophat5_sobel | 对tophat5计算3×3 Sobel幅值，按每帧幅值最大值缩放到0–255 |

二值中线的阈值始终是5。灰度条件不再做二值开运算或仅保留最大连通域，避免抹掉内部灰度。
raw的目标图像原样保留；其**渲染器**在虫体外像素拟合二次背景照明，用作虫体外的合成背景。这不是对输入执行Top-hat，报告中单独说明。

## 复现

在 `D:\code\wenlab\WormTracer` 的既有pixi环境执行：

```powershell
pixi run python -m unittest grayscale.test_model grayscale.test_orientation -v
pixi run python -m grayscale.pipeline --stage prepare
pixi run python -m grayscale.pipeline --stage geometry
pixi run python -m grayscale.pipeline --stage pilot
pixi run python -m grayscale.evaluate --label pilot
pixi run python -m grayscale.pipeline --stage ablation
pixi run python -m grayscale.evaluate --label ablation
pixi run python -m grayscale.pipeline --stage fit
pixi run python -m grayscale.evaluate --label full --videos
pixi run python -m grayscale.report
pixi run python -m grayscale.head_report
```

`--stage all`相当于prepare、geometry、fit；默认四种条件全部全量。
`--modes raw,tophat5`可选条件。pilot/ablation默认区间为零基17550–19349；ablation把沿体长的模板纹理平均掉，但保留横截面与其余优化设置。
试跑与全程不共用模板状态；试跑中途开始时只重放此前最后400个可靠帧。
全程从第0帧开始维护模板。无历史模板时保留二值解并标记，不借用后面帧的外观。

## 输出

修正版根目录：`D:\data\WormTracer_results\w5_20260824_182329_grayscale_v2`。
v1目录保留作对照并作为只读灰度缓存来源，v1后半段的头尾相关结果已知存在错误。
v2重用经逐项核对不变的前25,600帧及其模板检查点，后续重新定向、筛选可靠帧、维护模板并执行四组灰度拟合。
固定半径先验保持v1取值，以隔离方向修复；初始化、可靠帧、颈部比例、模型SHA256和优化参数均核对后才允许复用前缀。

- `full/<mode>/centerline_x.csv`、`centerline_y.csv`：每行原始一帧，每列头→尾的一个点，图像原始像素坐标。
- `full/<mode>/points.npy`：`39195 × 100 × 2`；`centerlines.npz`提供x/y。
- `quality_control.csv`：原文件名、二值/灰度来源、模板版本、模板最新来源帧、触边、画外、掩膜内比例、长度、突跳等。
- `head_orientation.csv`：逐帧方向状态、两个颈部候选到中心的距离、路径代价间隔及歧义标记；`full/<mode>/head_validation.json`记录最终方向验收及灰度回退。
- `template_updates.csv`及`template_history/*.npy`：更新来源与历史模板，支持审计和重现。
- `heldout_rendering.csv`：与优化采用不同随机种子的留出图像像素重建误差；不是人工中线准确率。
- `full/<mode>/full_centerline.mp4`：各模式原图叠加中线。
- `full/four_modes.mp4`：四模式对照；视频按名义30fps编码，实际采集时间保留在原文件名。
- `full/centerline_comparison.png`、`template_evolution.png`、`reconstruction.png`及`summary.json`。
- `pilot/`和`ablation/`：代表片段及去除纵向纹理的对照。

检查包括：全部输入帧恰好覆盖、坐标有限、可靠帧未被改动、模板只由可靠帧更新、每帧模板均早于当前帧、视频解码帧数。
触边和出视野仍会输出模型坐标，但质量标记拒绝将其作为完整虫体实测；不可见部分只由先验决定。

灰度重建误差降低或体长稳定，并不等于中线更接近真值。
没有人工真值时，不能根据不同灰度条件下不可直接比较的MAE选出“最准确”的模式；应结合可见区域、叠加图及纹理消融结果判断。
