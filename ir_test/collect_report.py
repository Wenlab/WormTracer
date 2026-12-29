"""Collect reproducible diagnostics; these are consistency checks, not GT accuracy."""
from pathlib import Path
import csv,json,subprocess,datetime
import cv2,numpy as np
from run_ir_test import stats
ROOT=Path(__file__).resolve().parent
records=[]
labels={'normal':'开头片段（含触边）','bend':'卷曲全过程','bend_th8':'卷曲阈值对照','edge':'结尾触边片段'}
for name in ['normal','bend','bend_th8','edge']:
    folder=ROOT/name
    s=json.loads((folder/'summary.json').read_text())
    data=np.load(folder/'centerlines.npz')
    ok,masks=cv2.imreadmulti(str(folder/'binary.tif'),flags=0);assert ok
    x,y,bx,by=[data[k] for k in ['x','y','skeleton_x','skeleton_y']]
    s['wormtracer'],length,inside=stats(x,y,masks)
    s['skeleton'],blength,binside=stats(bx,by,masks)
    s['matched_optimized_frames']={}
    for key,xx,yy in [('wormtracer',x,y),('skeleton',bx,by)]:
        s['matched_optimized_frames'][key]=stats(xx[::3],yy[::3],masks[::3])[0]
    maps=list(csv.DictReader((folder/'frame_map.csv').open()))
    height,width=masks[0].shape
    outside=np.any((x<0)|(x>=width)|(y<0)|(y>=height),axis=1)
    border=np.array([int(r['border_contact']) for r in maps],bool)
    qc=[]
    for i,r in enumerate(maps):
        qc.append(dict(**r,length_px=float(length[i]),skeleton_length_px=float(blength[i]),inside_fraction=float(inside[i]),skeleton_inside_fraction=float(binside[i]),out_of_bounds=int(outside[i]),optimized_sample=int(i%3==0),reject_fullbody=int(border[i] or outside[i] or inside[i]<.90)))
    with (folder/'quality_control.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=qc[0]);w.writeheader();w.writerows(qc)
    s['coordinate_outside_frame_fraction']=float(outside.mean())
    s['qc_rejected_fraction']=float(np.mean([r['reject_fullbody'] for r in qc]))
    s['files']=[maps[0]['filename'],maps[-1]['filename']]
    def timestamp(file):
        parts=file.split('__')[-1].split('_')
        return datetime.datetime.strptime(parts[0]+'_'+parts[1],'%Y%m%d_%H%M%S%f').isoformat(sep=' ')
    s['time_start'],s['time_end']=map(timestamp,s['files'])
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(folder/'comparison_h264.mp4')],text=True))
    assert int(probe['streams'][0]['nb_read_frames'])==s['count']
    s['video_validation']=probe
    (folder/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8')
    records.append(s)
(ROOT/'all_results.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
lines=['# 红外图像 + IR Analyzer 前处理 + WormTracer 实测','',
'## 结论','',
'这组红外图像可以通过 IR Analyzer 现有的去背景、二值化流程接入 WormTracer。对完整可见的卷曲片段，WormTracer 能在骨架退化时维持较连续、接近完整体长的中线。建议以阈值 5 作为当前起点；阈值 8 虽减少杂点，但没有在该卷曲片段获得更稳定的中线。触边/出视野的帧必须剔除或单独标记，不能把模型向画外延伸的线当作测得的完整中线。','',
'## 输入与范围','',
'原始目录：`D:\\data\\20260824\\w5\\session_20260824_182149\\image_20260824_182329`。共 39,195 张 368×362 的 8 位 TIFF，时间范围约 2026-08-24 18:23:29.921—18:45:17.196，约 30 Hz。原始数据保持不变。','',
'全程每 30 帧抽查一帧，共 1,307 帧，其中 53.79% 的最大连通虫体掩膜进入图像边缘 2 像素范围。这是触边风险的抽样比例，不是精确的全量截断率。','',
'实际拟合三个连续片段，卷曲片段使用两个阈值重复，共 4 次运行、3,902 个输出帧，覆盖 2,251 个不同原始帧；没有运行完整 39,195 帧。下面 # 编号指按文件名排序后的零基序列位置，原相机帧号和时间见各片段 frame_map.csv。','',
'## 实际前处理与参数','',
'直接从 `D:\\code\\wenlab\\IRAnalyze\\ir_analysis\\algorithm.py` 提取 `preprocess_frame` 函数的原始源码并执行；源码快照见 preprocess_snapshot.py，来源哈希见 input_info.json。这样使用同一前处理逻辑，又不需要引入未使用的 Qt、skan 等模块。没有修改 IRAnalyze 或 WormTracer 上游源码。','',
'流程：原图 → 3×3 高斯平滑（sigma=1.5）→ 3×3 开运算 9 次估计背景 → 原图减背景 → 5×5 中值滤波 → 固定阈值（5 或 8）→ 3×3 开运算 1 次 → 保留最大连通区域。未开启边缘增强；IR Analyzer 中 Sobel 等输出本身不参与 binary 阈值分支。','',
'WormTracer 19.5，rescale=0.5、Tscale=3、plot_n=100、speed=0.1、epoch_plus=1500，其余主要损失权重沿用官方示例。约 10 Hz 参与优化，然后线性插值回原始帧数；因此不是逐个原始帧独立拟合。输出坐标已恢复至原始图像像素尺度，是逐帧图像局部坐标，不是载物台世界坐标。','',
'环境沿用根目录 pixi.toml/pixi.lock：Python 3.11、PyTorch 2.7.1+cu128、RTX 5080。','',
'## 结果','',
'|片段|原始序列区间|阈值|触边帧比例|长度 CV：骨架 → WT|中线点落在掩膜内：WT|WT 耗时|',
'|---|---|---:|---:|---:|---:|---:|']
for s in records:
    lines.append(f'|{labels[s["name"]]}|{s["start"]}–{s["start"]+s["count"]-1}|{s["threshold"]}|{s["border_fraction"]:.1%}|{s["skeleton"]["length_cv"]:.1%} → {s["wormtracer"]["length_cv"]:.1%}|{s["wormtracer"]["inside_mean"]:.1%}|{s["elapsed_seconds"]:.1f} s|')
lines += ['',
'CV 是中线长度的标准差/均值。表中“骨架”是 WormTracer 自带的骨架初始化（包含填孔），不是 IR Analyzer 完整中心线/头尾跟踪器，因此本次没有证明比完整 IR Analyzer 更准确。长度稳定与掩膜内点比例是几何一致性指标，不能解释为真值精度。骨架初值被约束在虫体中不代表自接触时的身体走向正确。','',
'为了避免插值让时间平滑度比较失真，各 summary.json 另提供 matched_optimized_frames：只在真正参与优化的同一组帧上比较骨架和 WT。不要把 frame_step_median 简单视为误差，真实运动、载物台移动以及模型平滑都可能改变该值。','',
'卷曲阈值 5：1,651 帧中线长度中位数约 250.9 px，范围约 224.8–273.5 px；骨架初值的最短中线为 0 px（卷曲填孔后骨架退化）。WT 明显改善这一失效，但约 5% 的长度变化仍存在；重叠处的真实头尾、身体走向没有人工真值，不能认定已完全恢复。','',
'阈值 8 的卷曲结果长度 CV 约 6.5%，略差于阈值 5 的约 5.0%；中线更短，需警惕低对比度头尾被阈值裁短。当前证据不支持仅为减少杂点而升高阈值。','',
'开头、结尾片段包含出视野：中线可以外推到画面外，完整体长的稳定性可能只是长度约束的结果。quality_control.csv 将 border_contact、out_of_bounds、掩膜内点不足 90% 的帧标记为 reject_fullbody；该规则是透明的启发式筛选，不代表未标记帧都正确。','',
'## 查看结果','',
'- `bend/comparison_h264.mp4`：推荐先看，阈值 5，包含伸展 → 卷曲 → 伸展。','- `bend_th8/comparison_h264.mp4`：同一片段阈值 8 对照。','- `normal/comparison_h264.mp4`：开头片段，后半段触边。','- `edge/comparison_h264.mp4`：结尾触边片段。','',
'视频三列依次为：骨架初值叠加、WT 叠加原图、WT 叠加二值掩膜。青色为骨架初值，红色为 WT，绿色端点为自动判定的头端，未经过人工确认。视频按名义 30 fps 编码；少量原始缺帧的真实时间以 frame_map.csv 的文件名时间戳为准。','',
'每个片段目录包含：preview.png、metrics.png、summary.json、quality_control.csv、frame_map.csv、config.yaml、binary.tif、centerlines.npz；outputs/binary_output_N 中保存上游 x/y CSV、反向头尾 CSV、损失图与参数日志。centerlines.npz 的 x/y 与 skeleton_x/skeleton_y 均为原图像素坐标。','',
'## 复现','',
'```powershell','cd D:\\code\\wenlab\\WormTracer','pixi run python ir_test/run_ir_test.py --only bend','pixi run python ir_test/run_ir_test.py --only bend_th8','pixi run python ir_test/collect_report.py','```','',
'不指定 --only 将重跑所有 4 个片段。脚本会在 outputs 下保留递增编号的上游结果，更新当前片段的对照视频、NPZ 和 summary。首次只运行某个片段时，需要相应其他片段已存在才能汇总全部报告。','',
'## 使用建议','',
'适合继续用于离线姿态分析，尤其是完整可见的卷曲片段。生产管线应先做触边剔除、检测时序跳变，并对大幅重叠/异常损失帧加质量标记；头尾和自接触处保留人工复核。当前设置处理约 55 秒卷曲片段需约 100 秒 GPU 优化，不是实时处理配置。不要直接用出视野帧计算完整身体曲率或将跨视野跳变当作生物运动。']
(ROOT/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps([{k:s[k] for k in ['name','elapsed_seconds','border_fraction','coordinate_outside_frame_fraction','qc_rejected_fraction','time_start','time_end']} for s in records],indent=2))
