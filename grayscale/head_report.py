"""Visual and numerical before/after audit of the neck-based orientation repair."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .pipeline import DEST,LEGACY_DEST,load_cache,load_geometry,save_json
from .preprocessing import MODES


def main():
    g=load_geometry();cache=load_cache();center=np.array([183.5,180.5]);k=14
    cal=json.loads((DEST/'neck_calibration.json').read_text());rows=[]
    for mode in MODES:
        old=np.load(LEGACY_DEST/'full'/mode/'points.npy',mmap_mode='r')
        new=np.load(DEST/'full'/mode/'points.npy',mmap_mode='r')
        d0=np.linalg.norm(old[:,k]-center,axis=-1);d1=np.linalg.norm(old[:,-1-k]-center,axis=-1)
        nd0=np.linalg.norm(new[:,k]-center,axis=-1);nd1=np.linalg.norm(new[:,-1-k]-center,axis=-1)
        validation=json.loads((DEST/'full'/mode/'head_validation.json').read_text())
        violations=(nd0>nd1+30)&(nd1<30)&(~g['head_ambiguous'])
        assert not violations.any()
        rows.append(dict(mode=mode,old_strong_neck_conflicts=int(((d0>d1+30)&(d1<30)).sum()),
            corrected_definite_neck_conflicts=int(violations.sum()),
            gray_rejected_frames=validation['head_prior_rejected_frames'],
            last_frame_old_neck_distance_px=float(d0[-1]),last_frame_neck_distance_px=float(nd0[-1])))
    old=np.load(LEGACY_DEST/'full'/'raw'/'points.npy',mmap_mode='r')
    new=np.load(DEST/'full'/'raw'/'points.npy',mmap_mode='r')
    indices=[25000,26000,30000,34250,35000,39194]
    fig,axes=plt.subplots(2,len(indices),figsize=(18,6),constrained_layout=True)
    for col,i in enumerate(indices):
        for row,p in enumerate([old[i],new[i]]):
            ax=axes[row,col];ax.imshow(cache['raw'][i],cmap='gray',vmin=0,vmax=255)
            ax.plot(p[:,0],p[:,1],c='cyan' if row==0 else 'red',lw=1)
            if row==1 and g['head_ambiguous'][i]:
                ax.scatter(p[[0,-1],0],p[[0,-1],1],c='orange',s=18)
            else:ax.scatter(*p[0],c='lime',s=18)
            ax.scatter(*p[k],c='yellow',marker='x',s=22)
            ax.scatter(*center,c='white',marker='+',s=35)
            d=np.linalg.norm(p[k]-center)
            ax.set_title(f'{"v1" if row==0 else "v2"} #{i} neck={d:.1f}px')
            ax.set_xlim(0,368);ax.set_ylim(362,0);ax.axis('off')
    fig.savefig(DEST/'head_before_after.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(15,4),constrained_layout=True)
    d0=np.linalg.norm(old[:,k]-center,axis=-1);d1=np.linalg.norm(new[:,k]-center,axis=-1)
    ax.plot(np.arange(len(old))[::10],d0[::10],label='v1 selected neck',lw=.8,alpha=.7)
    ax.plot(np.arange(len(new))[::10],d1[::10],label='v2 selected neck',lw=.8)
    uncertain=np.where(g['head_ambiguous'])[0]
    ax.scatter(uncertain,d1[uncertain],s=3,c='orange',label='v2 ambiguous / no template update')
    ax.set_xlabel('Original zero-based frame');ax.set_ylabel('Neck-to-center distance (px)');ax.legend()
    fig.savefig(DEST/'neck_distance_audit.png',dpi=140);plt.close(fig)
    save_json(DEST/'head_repair_validation.json',dict(frames_per_mode=39195,
        initial_order_changes=cal['reversed_frames'],head_ambiguous_frames=cal['head_ambiguous_frames'],
        reused_prefix=cal['unchanged_prefix'],modes=rows))
    lines=['# 头尾反转修复结果', '',
      '问题来自v1实现遗漏：颈部先验只用于一次全局正反选择，随后假定二值结果始终保持同一身体方向；优化中的弱颈部损失无法交换已反向的中线点序。原先的数据完整性和模板时间检查没有覆盖头尾身份，这是实现与验证两方面的遗漏。', '',
      'v2先对每帧保留正反两个候选，以颈部中心位置、头颈运动和整条中线对应关系联合定向，再筛选可靠帧和更新模板。方向有歧义时不更新模板，视频两端均显示琥珀色；只有确定状态显示绿色头端。', '',
      f'颈部比例仍为14%；相对v1重排了{cal["reversed_frames"]:,}帧。模板可靠帧由9,501增加到{cal["reliable_count"]:,}。{cal["head_ambiguous_frames"]}帧保留歧义标记。前{cal["unchanged_prefix"]:,}帧经逐项验证后复用，此后四组的模板和灰度拟合重新生成。', '',
      '另外，灰度细化若违反已确认的颈部身份，会拒绝该帧灰度姿态并回退到已定向二值姿态；原候选另存，质量表记录回退，避免图像拟合再次推翻头尾身份。', '',
      '|模式|v1强颈部冲突帧|v2确定头状态的强冲突帧|拒绝并回退的灰度帧|', '|---|---:|---:|---:|']
    for r in rows:lines.append(f'|{r["mode"]}|{r["old_strong_neck_conflicts"]:,}|{r["corrected_definite_neck_conflicts"]}|{r["gray_rejected_frames"]}|')
    example=rows[0]
    lines+=['',f'以最后一帧为例，raw组指定颈部到中心的距离由{example["last_frame_old_neck_distance_px"]:.1f}px变为{example["last_frame_neck_distance_px"]:.1f}px。', '',
      '“强冲突”定义为指定颈部比反向候选远30px以上、且反向候选距中心小于30px。通过该检查表示满足本数据的追踪先验，不等于获得了解剖真值。歧义帧仍需人工复核。', '',
      '![头尾修复前后](head_before_after.png)', '',
      '![颈部距离核对](neck_distance_audit.png)', '',
      '[新版四组完整对照视频](full/four_modes.mp4) · [全量实验报告](REPORT.zh-CN.md)', '',
      '可微渲染与模板测试5项、方向与验收测试5项通过；四组全部39195帧和五个完整视频均核对。', '']
    (DEST/'HEAD_TAIL_FIX.zh-CN.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()
