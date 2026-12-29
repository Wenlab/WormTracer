"""Reproducible geometry/held-out rendering diagnostics and native-resolution videos."""
from pathlib import Path
import argparse
import csv
import json
import sys
import subprocess
import time
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .pipeline import (DEST,BASE,SOURCE,CONFIG,source_files,load_cache,load_geometry,image_for,
                       raw_background,evaluate_background,save_json,progress)
from .preprocessing import MODES
from .model import AdaptiveTemplate,straighten,render_pixels


def read_rows(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def appearance_before(folder, mode, index, cache, geom, start):
    """Recreate the exact template used at a frame, without any future appearance."""
    template=AdaptiveTemplate(alpha=CONFIG['template_alpha'])
    checkpoints=sorted((folder/'template_history').glob('*.npy'))
    checkpoints=[p for p in checkpoints if int(p.stem)<=index]
    begin=start
    if checkpoints:
        p=checkpoints[-1];begin=int(p.stem);template.image=np.load(p)
        template.updates=int(geom['reliable'][start:begin].sum())+min(400,int(geom['reliable'][:start].sum()))
        previous=np.where(geom['reliable'][:begin])[0]
        template.last_frame=int(previous[-1]) if len(previous) else -1
    elif start>0:
        for i in np.where(geom['reliable'][:start])[0][-400:]:
            strip,_=straighten(image_for(cache,mode,i),geom['points'][i],geom['radii'])
            template.update(strip,int(i),True)
    for i in range(begin,index):
        if geom['reliable'][i]:
            strip,_=straighten(image_for(cache,mode,i),geom['points'][i],geom['radii'])
            template.update(strip,i,True)
    return template.image


def line_stats(points,masks,reference):
    h,w=masks.shape[1:]
    lengths=np.linalg.norm(np.diff(points,axis=1),axis=-1).sum(-1)
    inside=[];bounds=[]
    for p,mask in zip(points,masks):
        valid=(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)
        xx=np.clip(np.rint(p[:,0]).astype(int),0,w-1);yy=np.clip(np.rint(p[:,1]).astype(int),0,h-1)
        inside.append(np.mean((mask[yy,xx]>0)&valid));bounds.append(not valid.all())
    return lengths,np.asarray(inside),np.asarray(bounds)


def heldout(folder,mode,points,cache,geom,start,end,longitudinal=True):
    difficult=np.where(~geom['reliable'][start:end])[0]+start
    indices=np.unique(np.r_[np.linspace(start,end-1,min(160,end-start),dtype=int),
                 difficult[np.linspace(0,len(difficult)-1,min(160,len(difficult)),dtype=int)] if len(difficult) else [start]])
    rows=[];device='cuda';h,w=cache['raw'].shape[1:]
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    for i in indices:
        template=appearance_before(folder,mode,int(i),cache,geom,start)
        if template is None: continue
        image=image_for(cache,mode,int(i))
        mask=np.asarray(np.load(BASE/'binary_masks.npy',mmap_mode='r')[i])
        roi=cv2.dilate(mask,np.ones((17,17),np.uint8))>0
        yy,xx=np.where(roi)
        rng=np.random.default_rng(1000000+int(i));choice=rng.choice(len(xx),min(len(xx),3000),replace=False)
        xy=np.c_[xx[choice],yy[choice]].astype(np.float32)
        obs=image[xy[:,1].astype(int),xy[:,0].astype(int)].astype(np.float32)/255
        bg=evaluate_background(raw_background(image,mask),xy,(h,w)) if mode=='raw' else np.zeros(len(xy),np.float32)
        tex=tensor(template[None,None]);pix=tensor(xy[None]);rad=tensor(geom['radii']);back=tensor(bg[None])
        with torch.no_grad():
            old,_=render_pixels(tensor(geom['points'][i:i+1]),pix,tex,rad,back,longitudinal_texture=longitudinal)
            new,_=render_pixels(tensor(points[i-start:i-start+1]),pix,tex,rad,back,longitudinal_texture=longitudinal)
        initial=np.abs(old.cpu().numpy()[0]-obs);final=np.abs(new.cpu().numpy()[0]-obs)
        nonsaturated=cache['raw'][i][xy[:,1].astype(int),xy[:,0].astype(int)]<254
        rows.append(dict(index=int(i),difficult=int(not geom['reliable'][i]),
            before_mae=float(initial.mean()),after_mae=float(final.mean()),
            before_nonsaturated_mae=float(initial[nonsaturated].mean()) if nonsaturated.any() else None,
            after_nonsaturated_mae=float(final[nonsaturated].mean()) if nonsaturated.any() else None))
    return rows


def evaluate(label='full'):
    cache=load_cache();geom=load_geometry();masks=np.load(BASE/'binary_masks.npy',mmap_mode='r')
    n,h,w=masks.shape;files=source_files();summaries={}
    for mode in MODES:
        folder=DEST/label/mode
        if not(folder/'completed.json').exists():continue
        config=json.loads((folder/'config.json').read_text());a,b=config['start'],config['end']
        p=np.load(folder/'points.npy',mmap_mode='r');assert p.shape==(b-a,100,2) and np.isfinite(p).all()
        lens,inside,out=line_stats(p,masks[a:b],geom['lengths'])
        meta=read_rows(folder/'frame_metadata.csv');assert len(meta)==b-a
        assert [int(r['index']) for r in meta]==list(range(a,b))
        assert all(int(r['template_last_frame'])<int(r['index']) for r in meta)
        assert all(not(int(r['gray_optimized']) and int(r['reliable_binary'])) for r in meta)
        updates=read_rows(folder/'template_updates.csv')
        assert all(geom['reliable'][int(r['index'])] for r in updates)
        selected=geom['reliable'][a:b];assert np.array_equal(p[selected],geom['points'][a:b][selected])
        base_lens,base_inside,base_out=line_stats(geom['points'][a:b],masks[a:b],geom['lengths'])
        neck=json.loads((DEST/'neck_calibration.json').read_text())
        head_distance=np.linalg.norm(p[:,neck['index']]-[(w-1)/2,(h-1)/2],axis=-1)
        opposite_distance=np.linalg.norm(p[:,-1-neck['index']]-[(w-1)/2,(h-1)/2],axis=-1)
        head_conflict=(head_distance>opposite_distance+30)&(opposite_distance<30)
        definite_conflict=head_conflict&(~geom['head_ambiguous'][a:b])
        assert not definite_conflict.any(),'A definite head label contradicts the tracked neck'
        jumps=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=-1).mean(1)]
        boundary=geom['border'][a:b];contact=geom['contact'][a:b]
        rows=[]
        for j,i in enumerate(range(a,b)):
            flags=[]
            if boundary[j]:flags.append('BORDER')
            if out[j]:flags.append('OUTSIDE')
            if inside[j]<.9:flags.append('LOW_OVERLAP')
            if jumps[j]>10:flags.append('JUMP')
            if bool(geom['head_ambiguous'][i]):flags.append('HEAD_AMBIGUOUS')
            if int(meta[j].get('head_prior_rejected',0)):flags.append('GRAY_HEAD_PRIOR_REJECTED')
            if int(meta[j]['no_template_fallback']) and not int(meta[j]['reliable_binary']):flags.append('NO_TEMPLATE')
            rows.append(dict(**meta[j],filename=files[i].name,length_px=float(lens[j]),
                inside_fraction=float(inside[j]),out_of_bounds=int(out[j]),
                neck_center_distance_px=float(head_distance[j]),
                opposite_neck_center_distance_px=float(opposite_distance[j]),
                displacement_px=float(jumps[j]),reject_fullbody=int(bool(flags)),qc_flag=';'.join(flags)))
        write_csv(folder/'quality_control.csv',rows)
        held=heldout(folder,mode,p,cache,geom,a,b,longitudinal=config['longitudinal'])
        write_csv(folder/'heldout_rendering.csv',held)
        subgroups={}
        for name,sel in [('all',np.ones(b-a,bool)),('complete',~boundary),('difficult',~selected),('difficult_complete',~selected&~boundary),('self_contact',contact)]:
            if not sel.any():continue
            subgroups[name]=dict(frames=int(sel.sum()),length_cv=float(lens[sel].std()/lens[sel].mean()),
                baseline_length_cv=float(base_lens[sel].std()/base_lens[sel].mean()),
                inside_mean=float(inside[sel].mean()),baseline_inside_mean=float(base_inside[sel].mean()),
                outside_fraction=float(out[sel].mean()),mean_change_from_binary_px=float(np.linalg.norm(p[sel]-geom['points'][a:b][sel],axis=-1).mean()))
        difficult_held=[r for r in held if r['difficult']]
        summary=dict(mode=mode,frames=b-a,shape=list(p.shape),start=a,end=b,
            reliable_binary_frames=int(selected.sum()),grayscale_fitted_frames=int(sum(int(r['gray_optimized']) for r in meta)),
            no_template_fallback_frames=int(sum(int(r['no_template_fallback']) and not int(r['reliable_binary']) for r in meta)),
            border_fraction=float(boundary.mean()),qc_rejected_fraction=float(np.mean([r['reject_fullbody'] for r in rows])),
            subgroups=subgroups,heldout_difficult_count=len(difficult_held),
            heldout_before_mae=float(np.mean([r['before_mae'] for r in difficult_held])) if difficult_held else None,
            heldout_after_mae=float(np.mean([r['after_mae'] for r in difficult_held])) if difficult_held else None,
            temporal_interpolation=False,native_resolution=[h,w],
            head_ambiguous_frames=int(geom['head_ambiguous'][a:b].sum()),
            gray_head_prior_rejected_frames=int(sum(int(r.get('head_prior_rejected',0)) for r in meta)),
            definite_head_neck_conflict_frames=int(definite_conflict.sum()),
            validation='finite coordinates; exact frame coverage; reliable binary lines fixed; all template updates from reliable frames; all per-frame templates strictly older than frame')
        save_json(folder/'summary.json',summary);summaries[mode]=summary
        np.savetxt(folder/'centerline_x.csv',p[...,0],delimiter=',',fmt='%.4f')
        np.savetxt(folder/'centerline_y.csv',p[...,1],delimiter=',',fmt='%.4f')
        np.savez_compressed(folder/'centerlines.npz',x=p[...,0],y=p[...,1])
        progress('evaluated',label=label,mode=mode,frames=b-a)
    save_json(DEST/label/'summary.json',summaries)
    previews(label,summaries)
    return summaries


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def previews(label,summaries):
    if not summaries:return
    geom=load_geometry();cache=load_cache()
    a=next(iter(summaries.values()))['start'];b=next(iter(summaries.values()))['end']
    indices=[i for i in [0,17550,17850,18000,18300,18600,18900,19300,30000,39194] if a<=i<b]
    if not indices:indices=np.linspace(a,b-1,6,dtype=int).tolist()
    fig,axes=plt.subplots(len(indices),5,figsize=(16,3*len(indices)),squeeze=False,constrained_layout=True)
    for row,i in enumerate(indices):
        raw=cache['raw'][i]
        for col,mode in enumerate(['binary',*MODES]):
            ax=axes[row,col];ax.imshow(raw,cmap='gray',vmin=0,vmax=255)
            p=geom['points'][i] if mode=='binary' else np.load(DEST/label/mode/'points.npy',mmap_mode='r')[i-a]
            ax.plot(p[:,0],p[:,1],c='cyan' if mode=='binary' else 'red',lw=.8)
            ax.scatter(*p[0],s=9,c='lime');ax.set_title(f'{mode} #{i}');ax.axis('off')
    fig.savefig(DEST/label/'centerline_comparison.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(15,10),constrained_layout=True)
    for r,mode in enumerate(MODES):
        folder=DEST/label/mode
        if mode not in summaries:continue
        histories=sorted((folder/'template_history').glob('*.npy'))
        choices=np.linspace(0,len(histories)-1,3,dtype=int)
        for c,k in enumerate(choices):
            template=np.load(histories[k]);axes[r,c].imshow(template.T,cmap='gray',aspect='auto',vmin=0,vmax=1)
            axes[r,c].set_title(f'{mode} before #{histories[k].stem}');axes[r,c].set_xlabel('head → tail');axes[r,c].set_ylabel('signed transverse position')
    fig.savefig(DEST/label/'template_evolution.png',dpi=140);plt.close(fig)
    reconstruction(label,cache,geom,summaries)


def reconstruction(label,cache,geom,summaries):
    first=next(iter(summaries.values()));a,b=first['start'],first['end']
    i=18300 if a<=18300<b else (a+b)//2
    h,w=cache['raw'].shape[1:]
    yy,xx=np.mgrid[:h,:w];xy=np.c_[xx.ravel(),yy.ravel()].astype(np.float32)
    mask=np.load(BASE/'binary_masks.npy',mmap_mode='r')[i]
    fig,axes=plt.subplots(4,4,figsize=(14,12),constrained_layout=True)
    tensor=lambda z:torch.as_tensor(z,dtype=torch.float32,device='cuda')
    for r,mode in enumerate(MODES):
        if mode not in summaries:continue
        folder=DEST/label/mode;image=image_for(cache,mode,i)
        p=np.load(folder/'points.npy',mmap_mode='r')[i-a]
        texture=appearance_before(folder,mode,i,cache,geom,a)
        if texture is None:continue
        if label=='ablation': texture=np.repeat(texture.mean(0,keepdims=True),len(texture),axis=0)
        coefficient=raw_background(image,mask) if mode=='raw' else None
        values=[]
        for begin in range(0,len(xy),4096):
            pix=xy[begin:begin+4096]
            bg=evaluate_background(coefficient,pix,(h,w)) if coefficient is not None else np.zeros(len(pix),np.float32)
            with torch.no_grad():
                pred,_=render_pixels(tensor(p[None]),tensor(pix[None]),tensor(texture[None,None]),tensor(geom['radii']),tensor(bg[None]))
            values.extend(pred.cpu().numpy().ravel())
        rendered=np.asarray(values).reshape(h,w)
        axes[r,0].imshow(image,cmap='gray',vmin=0,vmax=255);axes[r,0].set_title(f'{mode} input #{i}')
        axes[r,1].imshow(rendered,cmap='gray',vmin=0,vmax=1);axes[r,1].set_title('rendered frozen template')
        axes[r,2].imshow(np.abs(rendered-image/255),cmap='magma',vmin=0,vmax=.5);axes[r,2].set_title('absolute residual')
        axes[r,3].imshow(texture.T,cmap='gray',aspect='auto',vmin=0,vmax=1);axes[r,3].set_title('template BEFORE frame')
        for ax in axes[r]:ax.axis('off')
    fig.savefig(DEST/label/'reconstruction.png',dpi=130);plt.close(fig)


def videos():
    cache=load_cache();geom=load_geometry();files=source_files()
    arrays={mode:np.load(DEST/'full'/mode/'points.npy',mmap_mode='r') for mode in MODES}
    rejected={mode:np.array([int(r.get('head_prior_rejected',0)) for r in read_rows(DEST/'full'/mode/'frame_metadata.csv')],bool) for mode in MODES}
    n,h,w=cache['raw'].shape
    fps=30.
    exe=Path(sys.executable).parent/'Library'/'bin'/'ffmpeg.exe'
    # ffmpeg is part of the existing pixi environment.
    exe=str(exe) if exe.exists() else 'ffmpeg'
    pipes={};logs=[]
    for mode in MODES:
        path=DEST/'full'/mode/'full_centerline.mp4'
        log=(path.parent/'ffmpeg.log').open('wb');logs.append(log)
        cmd=[exe,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','bgr24',
            '-video_size',f'{w}x{h+40}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264',
            '-preset','veryfast','-threads','3','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        pipes[mode]=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
    comparison=DEST/'full'/'four_modes.mp4';log=(DEST/'full'/'comparison_ffmpeg.log').open('wb');logs.append(log)
    cmd=[exe,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{w*2}x{(h+40)*2}',
        '-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','6','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(comparison)]
    multi=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
    try:
        for i in range(n):
            panels=[]
            for mode in MODES:
                panel=np.zeros((h+40,w,3),np.uint8);panel[40:]=cv2.cvtColor(cache['raw'][i],cv2.COLOR_GRAY2BGR)
                p=arrays[mode][i];ip=np.rint(p).astype(np.int32)
                cv2.polylines(panel[40:],[ip],False,(0,0,255),1,cv2.LINE_AA)
                ambiguous=bool(geom['head_ambiguous'][i])
                if ambiguous:
                    cv2.circle(panel[40:],tuple(ip[0]),2,(0,180,255),-1)
                    cv2.circle(panel[40:],tuple(ip[-1]),2,(0,180,255),-1)
                else:cv2.circle(panel[40:],tuple(ip[0]),2,(0,255,0),-1)
                which='binary/template update' if geom['reliable'][i] else 'gray/frozen template'
                if rejected[mode][i]:which='binary/head prior fallback'
                cv2.putText(panel,f'{mode} #{i} {which}',(5,15),cv2.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1,cv2.LINE_AA)
                if ambiguous:cv2.putText(panel,'HEAD UNCERTAIN: both tips amber',(5,32),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,180,255),1)
                elif geom['border'][i]:cv2.putText(panel,'BORDER: full-body result unreliable',(5,32),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,180,255),1)
                pipes[mode].stdin.write(panel.tobytes());panels.append(panel)
            canvas=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]);multi.stdin.write(canvas.tobytes())
            if (i+1)%2000==0:progress('video',completed=i+1,total=n)
    finally:
        for process in [*pipes.values(),multi]:process.stdin.close()
        codes=[process.wait() for process in [*pipes.values(),multi]]
        for log in logs:log.close()
    if any(codes):raise RuntimeError(f'video encoding failed: {codes}')
    probes=[]
    probe_exe=str(Path(exe).with_name('ffprobe.exe')) if Path(exe).is_absolute() else 'ffprobe'
    for path in [DEST/'full'/mode/'full_centerline.mp4' for mode in MODES]+[comparison]:
        result=json.loads(subprocess.check_output([probe_exe,'-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(path)],text=True))
        assert int(result['streams'][0]['nb_read_frames'])==n
        probes.append(dict(path=str(path),**result['streams'][0]))
    save_json(DEST/'full'/'video_validation.json',probes)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='full');parser.add_argument('--videos',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(1);torch.set_num_threads(4)
    evaluate(args.label)
    if args.videos: videos()


if __name__=='__main__':
    import sys
    main()
