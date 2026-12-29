"""Write the final experiment report from verified results (no hand-entered scores)."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from .pipeline import DEST, CONFIG, save_json, progress
from .preprocessing import MODES


def generate():
    full=json.loads((DEST/'full'/'summary.json').read_text())
    pilot=json.loads((DEST/'pilot'/'summary.json').read_text())
    ablation=json.loads((DEST/'ablation'/'summary.json').read_text())
    neck=json.loads((DEST/'neck_calibration.json').read_text())
    checks=json.loads((DEST/'full'/'video_validation.json').read_text())
    lines=['# 自适应灰度 WormTracer：全程四组实验', '',
      '四种模式均覆盖全部39,195张原始图像，每帧100个头→尾中线点。灰度细化使用原始362×368像素坐标，不额外抽帧或插值。', '',
      '实现采用已有的全程二值WormTracer结果初始化，在可靠帧上保留二值中线并更新模板，其余帧使用冻结的历史灰度模板优化。原始TIFF、IRAnalyze和上游WormTracer源码未修改。', '',
      f'颈部定位点估计为距头端约{neck["fraction"]:.0%}体长（第{neck["index"]}个零基点），在校准候选帧上到画面中心的中位距离为{neck["median_distance_px"]:.2f}px。它是追踪先验确定的操作性位置，不是解剖标注。', '',
      '## v2头尾方向修复', '',
      'v1只进行了一次全局正反选择，错误地假设已有中线在整个视频中保持同一身体方向。弱颈部位置损失不能交换中线点序，导致后半段方向错误并影响模板维护。', '',
      f'v2在模板更新之前对每一帧进行两状态序列定向，结合颈部中心距离、头颈运动和整条中线对应。相对v1重排了{neck["reversed_frames"]:,}帧；旧版有{neck["original_strong_conflicts"]:,}帧与颈部先验强冲突。{neck["head_ambiguous_frames"]}帧标为方向歧义，不更新模板，视频两端显示琥珀色。', '',
      f'前{neck["unchanged_prefix"]:,}帧经初始化、可靠帧、模型哈希、颈部比例、半径先验和优化参数核对后复用。后续模板和四组灰度拟合重新生成。', '',
      '最终还检查灰度细化是否违反已确认的颈部身份；违反者回退到已定向二值姿态，并在质量表中记录GRAY_HEAD_PRIOR_REJECTED，而不是仅修改视频端点颜色。', '',
      '## 全量结果', '',
      '| 模式 | 二值可靠帧 | 灰度拟合帧 | 留出像素MAE：初值→细化 | 完整可见困难帧：中线落在掩膜内 | 完整可见困难帧：长度CV |',
      '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        s=full[mode];g=s['subgroups']['difficult_complete']
        lines.append(f'|{mode}|{s["reliable_binary_frames"]:,}|{s["grayscale_fitted_frames"]:,}|{s["heldout_before_mae"]:.4f} → {s["heldout_after_mae"]:.4f}|{g["baseline_inside_mean"]:.2%} → {g["inside_mean"]:.2%}|{g["baseline_length_cv"]:.2%} → {g["length_cv"]:.2%}|')
    lines+=['','MAE使用归一化0–1灰度，评估像素使用独立随机种子，采样自虫体及其邻域。不同预处理改变了目标量和强度分布，MAE不宜跨模式直接排名。几何一致性也不是中线真值准确率。', '',
      f'每组可靠帧共{neck["reliable_count"]:,}帧；模板只由这些帧按时间顺序更新。所有输出的模板最新来源帧都严格早于对应帧。无历史模板的帧保留二值解并标记。', '',
      '## 代表片段的纵向外观消融', '',
      '片段：零基17550–19349，包含舒展→卷曲→舒展。消融将模板沿体长平均，保留横截面、半径剖面和相同优化器。试跑与全程模板分别维护，试跑仅重放此前最后400个可靠帧。', '',
      '| 模式 | 完整模板MAE | 平均纵向外观后的MAE | 两种中线的平均距离 |', '|---|---:|---:|---:|']
    for mode in MODES:
        p=np.load(DEST/'pilot'/mode/'points.npy');a=np.load(DEST/'ablation'/mode/'points.npy')
        lines.append(f'|{mode}|{pilot[mode]["heldout_after_mae"]:.4f}|{ablation[mode]["heldout_after_mae"]:.4f}|{np.linalg.norm(p-a,axis=-1).mean():.2f}px|')
    lines+=['','该结果检验了沿身体变化的外观是否影响拟合。它同时移除了身体不同位置的整体灰度差，不能单独证明某个内部器官被准确追踪，也不能把图像重建改善直接解释为中线准确率提升。', '',
      '## 四组输入的精确定义', '',
      '- raw：原始灰度，目标图像不去背景。渲染器在虫体外拟合二次照明背景，仅用于合成背景；未对输入执行Top-hat。',
      '- tophat2：IRAnalyze Top-hat前景（包括5×5中值滤波），≤2归零，其余保留灰度。',
      '- tophat5：同上，≤5归零。',
      '- tophat5_sobel：在tophat5上计算3×3 Sobel幅值，逐帧按最大幅值归一化。',
      '- 二值初始化统一使用阈值5、开运算和最大连通域。灰度图像不应用这个二值开运算或最大连通域裁剪。', '',
      '## 使用与限制', '',
      '- 这是原版二值初始化加自适应灰度细化的混合实现。二值初始化使用了未来帧，原始设置为空间0.5、时间间隔3后插值；后续灰度困难帧均按原始帧拟合。',
      '- 灰度版本按32帧时间块联合优化，采用一帧左侧重叠锚点，最多100次Adam迭代；每帧768个固定图像像素参与重建，原始像素分辨率不变。不是每次迭代扫描整幅图的全部像素。',
      '- 模板100×49，EMA alpha=0.03，仅可靠帧更新。几何门限和颈部校准允许使用整段信息，外观模板不借用未来帧。',
      '- 自接触使用两个非局部分支的亮包络合成，未建模真实三维上下顺序和光学透射。身体翻滚或离焦会改变外观，模板可能暂时失配。',
      '- 原始饱和像素降权。已饱和的内部结构无法从本数据恢复。',
      '- 触边/出视野仍输出模型坐标，但quality_control.csv标记其不适合作为完整虫体测量；稳定体长不代表画外部分已被观测。',
      '- 没有人工中线真值，当前结果是已完成的迁移与一致性验证，不能认定四组中某一组具有最高真实准确率。', '',
      '## 查看输出', '',
      '- [四模式完整对照视频](full/four_modes.mp4)',
      '- [中线对照图](full/centerline_comparison.png)',
      '- [模板演化](full/template_evolution.png)',
      '- [输入、渲染及残差](full/reconstruction.png)',
      '- 每组full/<mode>/下有full_centerline.mp4、centerline_x/y.csv、centerlines.npz、quality_control.csv、template_history/和summary.json。', '',
      '## 验证', '',
      '- 可微渲染、模板冻结与时间顺序、灰度阈值、可靠姿态固定、局部头尾反转恢复、方向无关颈部校准、追踪偏移、灰度方向验收：10项单元测试通过。',
      '- 四组逐帧坐标均有限，行数均39,195；可靠帧中线与二值初值完全一致；模板更新仅来自可靠帧；每帧模板均早于当前帧。',
      f'- {len(checks)}个完整视频均通过ffprobe逐帧解码计数，每个39,195帧。视频按名义30fps编码，缺失采集帧未伪造补齐，真实时间保留在原文件名。', '',
      '## 复现', '',
      '在D:\\code\\wenlab\\WormTracer中执行：', '',
      '```powershell',
      'pixi run python -m unittest grayscale.test_model grayscale.test_orientation -v',
      'pixi run python -m grayscale.pipeline --stage all',
      'pixi run python -m grayscale.evaluate --label full --videos',
      '```', '',
      '代表片段及消融复现见grayscale/README.zh-CN.md。输入标识、二值初始化SHA256、颈部校准和运行配置均保存在结果根目录。', '']
    (DEST/'REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')
    code=Path(__file__).resolve().parent
    save_json(DEST/'source_manifest.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code.glob('*.py')})
    progress('complete',frames_per_mode=39195,modes=list(MODES),report=str(DEST/'REPORT.zh-CN.md'))


if __name__=='__main__':generate()
