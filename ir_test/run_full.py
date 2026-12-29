"""Full recording, checkpointed overlapping WormTracer processing and streaming video export."""
from pathlib import Path
import os
os.environ.setdefault('MPLBACKEND','Agg')
import argparse,contextlib,csv,datetime,gc,hashlib,json,random,subprocess,time,traceback
import cv2,numpy as np,torch,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from preprocess_snapshot import preprocess_frame
from WormTracer import wt

HERE=Path(__file__).resolve().parent
SOURCE=Path(json.loads((HERE/'input_info.json').read_text())['source'])
DEST=Path(r'D:\data\WormTracer_results\w5_20260824_182329')

def save_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)

def stamp(path):
    parts=path.name.split('__')[-1].split('_')
    return datetime.datetime.strptime(parts[0]+'_'+parts[1],'%Y%m%d_%H%M%S%f')

def progress(stage,**kwargs):
    value=dict(stage=stage,updated=datetime.datetime.now().isoformat(),**kwargs)
    save_json(DEST/'progress.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)

def prepare(files):
    shape=cv2.imread(str(files[0]),0).shape
    cache=DEST/'binary_masks.npy';state=DEST/'preprocess_progress.json'
    begin=json.loads(state.read_text())['completed'] if state.exists() else 0
    masks=np.lib.format.open_memmap(cache,mode='r+' if cache.exists() else 'w+',dtype=np.uint8,shape=(len(files),*shape))
    if begin<len(files):
        for i in range(begin,len(files)):
            raw=cv2.imread(str(files[i]),0)
            if raw is None or raw.shape!=shape:raise ValueError(f'Cannot read or shape changed: {files[i]}')
            binary=preprocess_frame(raw,5,[])['binary']
            n,labels,stats,cent=cv2.connectedComponentsWithStats(binary)
            masks[i]=np.uint8(labels==(1+np.argmax(stats[1:,4])))*255 if n>1 else 0
            if (i+1)%1000==0 or i+1==len(files):
                masks.flush();save_json(state,dict(completed=i+1,count=len(files)))
                progress('preprocess',completed=i+1,total=len(files))
    return masks

def build_plan(n):
    path=DEST/'plan.json'
    if path.exists():return json.loads(path.read_text())
    timeline=list(csv.DictReader((HERE/'timeline_scan.csv').open()))
    boundaries=[0]
    for target in range(1800,n,1800):
        candidates=[r for r in timeline if abs(int(r['index'])-target)<=240 and float(r['compactness'])<.25 and int(r['endpoints'])==2]
        complete=[r for r in candidates if not int(r['edge'])]
        candidates=complete or candidates
        boundary=int(min(candidates,key=lambda r:abs(int(r['index'])-target))['index']) if candidates else target
        if boundary-boundaries[-1]>=900:boundaries.append(boundary)
    if n-boundaries[-1]<600:boundaries.pop()
    boundaries.append(n)
    plan=[dict(id=i,start=a,end=b,window_start=max(0,a-180),window_end=min(n,b+180)) for i,(a,b) in enumerate(zip(boundaries[:-1],boundaries[1:]))]
    save_json(path,plan);return plan

def optimize(files,masks,plan):
    n=len(files);x=np.full((n,100),np.nan);y=x.copy();owners=np.full(n,-1,dtype=int);records=[]
    base=yaml.safe_load((HERE.parent/'demo/config.yaml').read_text(encoding='utf-8-sig'))
    base.update(rescale=.5,Tscale=3,speed=.1,epoch_plus=1500,SaveCenterlinedWormsSerial=False,SaveCenterlinedWormsMovie=False,SaveCenterlinedWormsMultitiff=False)
    for p in plan:
        folder=DEST/'chunks'/f'{p["id"]:03d}';folder.mkdir(parents=True,exist_ok=True)
        checkpoint=folder/'centerlines.npz';meta=folder/'completed.json'
        if not (checkpoint.exists() and meta.exists()):
            progress('optimize',chunk=p['id']+1,chunks=len(plan),completed=p['start'],total=n,window=[p['window_start'],p['window_end']])
            started=time.perf_counter();success=False;errors=[]
            attempts=[(p['window_start'],p['window_end'],.5),(max(0,p['start']-600),min(n,p['end']+600),.4)]
            for attempt,(start,end,rescale) in enumerate(attempts):
                work=folder/f'attempt_{attempt+1}';work.mkdir(exist_ok=True)
                tiff=work/'binary.tif'
                pages=[Image.fromarray(np.array(m)) for m in masks[start:end]]
                pages[0].save(tiff,save_all=True,append_images=pages[1:],compression='tiff_deflate')
                del pages
                params=base.copy();params['rescale']=rescale
                config=work/'config.yaml';config.write_text(yaml.safe_dump(params),encoding='utf-8')
                outputs=work/'outputs';outputs.mkdir(exist_ok=True)
                before=set(outputs.iterdir())
                random.seed(0);np.random.seed(0);torch.manual_seed(0)
                try:
                    with (work/'console.log').open('w',encoding='utf-8',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        wt.run(str(config),str(tiff),str(outputs))
                    out,=set(outputs.iterdir())-before
                    xx=np.loadtxt(next(out.glob('*_x.csv')),delimiter=',');yy=np.loadtxt(next(out.glob('*_y.csv')),delimiter=',')
                    if xx.shape!=(end-start,100) or yy.shape!=xx.shape or not(np.isfinite(xx).all() and np.isfinite(yy).all()):raise ValueError('Invalid output coordinates')
                    np.savez_compressed(checkpoint,x=xx,y=yy)
                    record=dict(**p,actual_window_start=start,actual_window_end=end,rescale=rescale,elapsed_seconds=round(time.perf_counter()-started,2),status='optimized',output=str(out),errors=errors)
                    save_json(meta,record);success=True;break
                except Exception:
                    error=traceback.format_exc();errors.append(error);(work/'error.txt').write_text(error,encoding='utf-8')
                    progress('retry',chunk=p['id']+1,error=error.splitlines()[-1],attempt=attempt+1)
                    torch.cuda.empty_cache();gc.collect()
            if not success:
                raise RuntimeError(f'Chunk {p["id"]} failed twice; previous chunks are checkpointed. Last error: {errors[-1]}')
        record=json.loads(meta.read_text());data=np.load(checkpoint);xx=data['x'];yy=data['y'];start=record['actual_window_start']
        # Match direction using the same frames in the overlap, never assume each chunk's head decision agrees.
        overlap_end=min(p['start'],record['actual_window_end'])
        overlap=np.arange(start,overlap_end)
        valid=overlap[np.isfinite(x[overlap]).all(1)]
        flipped=False
        if len(valid):
            local=valid-start
            direct=np.median(np.mean((xx[local]-x[valid])**2+(yy[local]-y[valid])**2,axis=1))
            reverse=np.median(np.mean((xx[local,::-1]-x[valid])**2+(yy[local,::-1]-y[valid])**2,axis=1))
            flipped=bool(reverse<direct)
            if flipped:xx=xx[:,::-1];yy=yy[:,::-1]
        a,b=p['start'],p['end'];x[a:b]=xx[a-start:b-start];y[a:b]=yy[a-start:b-start];owners[a:b]=p['id']
        record['reversed_to_previous_chunk']=flipped;records.append(record)
        progress('optimized',chunk=p['id']+1,chunks=len(plan),completed=b,total=n)
        del data,xx,yy;plt.close('all');torch.cuda.empty_cache();gc.collect()
    assert np.isfinite(x).all() and np.isfinite(y).all() and (owners>=0).all()
    np.savez_compressed(DEST/'centerlines.npz',x=x,y=y,chunk_id=owners)
    np.savetxt(DEST/'centerline_x.csv',x,delimiter=',',fmt='%.6f')
    np.savetxt(DEST/'centerline_y.csv',y,delimiter=',',fmt='%.6f')
    save_json(DEST/'chunk_summary.json',records)
    return x,y,owners

def quality(files,masks,x,y,owners):
    n=len(files);h,w=masks.shape[1:];rows=[]
    lengths=np.hypot(np.diff(x,axis=1),np.diff(y,axis=1)).sum(1)
    for i,(file,mask) in enumerate(zip(files,masks)):
        border=bool(np.any(mask[:2]) or np.any(mask[-2:]) or np.any(mask[:,:2]) or np.any(mask[:,-2:]))
        valid=(x[i]>=0)&(x[i]<w)&(y[i]>=0)&(y[i]<h)
        xx=np.clip(np.rint(x[i]).astype(int),0,w-1);yy=np.clip(np.rint(y[i]).astype(int),0,h-1)
        inside=float(np.mean((mask[yy,xx]>0)&valid));out=bool(not valid.all())
        jump=float(np.hypot(x[i]-x[i-1],y[i]-y[i-1]).mean()) if i else 0.
        seam=bool(i and owners[i]!=owners[i-1])
        reasons=[]
        if border:reasons.append('BORDER')
        if out:reasons.append('OUTSIDE')
        if inside<.9:reasons.append('LOW_OVERLAP')
        if jump>10:reasons.append('JUMP')
        row=dict(index=i,camera_frame=int(file.stem.split('_')[-1]),timestamp=stamp(file).isoformat(sep=' ',timespec='milliseconds'),filename=file.name,chunk_id=int(owners[i]),border_contact=int(border),out_of_bounds=int(out),inside_fraction=inside,length_px=float(lengths[i]),frame_displacement_px=jump,chunk_boundary=int(seam),qc_flag=';'.join(reasons),reject_fullbody=int(bool(reasons)))
        rows.append(row)
    with (DEST/'quality_control.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return rows

def render(files,masks,x,y,rows):
    n=len(files);h,w=masks.shape[1:]
    duration=(stamp(files[-1])-stamp(files[0])).total_seconds()+1/30
    fps=n/duration
    progress('render',completed=0,total=n,fps=fps)
    pipes=[];logs=[]
    paths=[DEST/'full_centerline.mp4',DEST/'full_comparison.mp4']
    for path,width in zip(paths,[w,w*2]):
        log=(DEST/(path.stem+'_ffmpeg.log')).open('wb');logs.append(log)
        cmd=['ffmpeg','-y','-hide_banner','-loglevel','warning','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{width}x{h+48}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
        pipes.append(subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log))
    try:
        for i,(file,mask,row) in enumerate(zip(files,masks,rows)):
            raw=cv2.imread(str(file),0);left=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR);right=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
            points=np.rint(np.c_[x[i],y[i]]).astype(np.int32)
            for panel in (left,right):
                cv2.polylines(panel,[points],False,(0,0,255),1,cv2.LINE_AA)
                cv2.circle(panel,tuple(points[0]),2,(0,255,0),-1)
            single=np.zeros((h+48,w,3),np.uint8);single[48:]=left
            color=(0,180,255) if row['reject_fullbody'] else (100,255,100)
            label=row['qc_flag'] or 'visible / check head-tail'
            cv2.putText(single,f'{i+1}/{n}  {row["timestamp"][11:]}',(5,15),cv2.FONT_HERSHEY_SIMPLEX,.41,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(single,label,(5,34),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
            comp=np.zeros((h+48,w*2,3),np.uint8);comp[:,:w]=single;comp[48:,w:]=right
            cv2.putText(comp,'IRAnalyze binary + WormTracer',(w+5,18),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
            for pipe,frame in zip(pipes,[single,comp]):pipe.stdin.write(frame.tobytes())
            if (i+1)%1000==0 or i+1==n:progress('render',completed=i+1,total=n)
    finally:
        for pipe in pipes:
            if pipe.stdin:pipe.stdin.close()
        codes=[pipe.wait() for pipe in pipes]
        for log in logs:log.close()
    if any(codes):raise RuntimeError(f'ffmpeg failed: {codes}')
    videos=[]
    for path in paths:
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,duration,avg_frame_rate','-of','json',str(path)],text=True))
        assert int(probe['streams'][0]['nb_read_frames'])==n,probe
        videos.append(dict(path=str(path),bytes=path.stat().st_size,probe=probe))
    return videos

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--export-only',action='store_true');args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True);files=sorted(SOURCE.glob('*.tiff'));assert len(files)==39195
    identity=dict(source=str(SOURCE),frames=len(files),first=files[0].name,last=files[-1].name,threshold=5,rescale=.5,Tscale=3,plot_n=100,epoch_plus=1500,speed=.1,preprocess_sha256=hashlib.sha256((HERE/'preprocess_snapshot.py').read_bytes()).hexdigest())
    identity_path=DEST/'input_config.json'
    if identity_path.exists():assert json.loads(identity_path.read_text())==identity,'Input/config differs from checkpoint'
    else:save_json(identity_path,identity)
    torch.set_num_threads(8);plt.show=lambda *a,**k:plt.close('all')
    started=time.perf_counter();masks=prepare(files);plan=build_plan(len(files))
    if args.export_only:
        data=np.load(DEST/'centerlines.npz');x,y,owners=[data[k] for k in ['x','y','chunk_id']]
    else:x,y,owners=optimize(files,masks,plan)
    rows=quality(files,masks,x,y,owners);videos=render(files,masks,x,y,rows)
    summary=dict(**identity,video_frame_count=len(files),coordinate_shape=list(x.shape),start=rows[0]['timestamp'],end=rows[-1]['timestamp'],chunks=len(plan),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,elapsed_this_invocation_seconds=round(time.perf_counter()-started,2),border_fraction=float(np.mean([r['border_contact'] for r in rows])),outside_fraction=float(np.mean([r['out_of_bounds'] for r in rows])),qc_rejected_fraction=float(np.mean([r['reject_fullbody'] for r in rows])),videos=videos,validation='all input frames covered exactly once; finite 39195x100 coordinates; decoded MP4 frame counts match inputs')
    save_json(DEST/'summary.json',summary)
    (DEST/'README.zh-CN.md').write_text('# 全程 WormTracer 中线结果\n\n- full_centerline.mp4：原始红外图 + 红色中线，绿色端点为未经人工确认的头端。\n- full_comparison.mp4：左侧原图叠加，右侧 IR Analyzer 二值图叠加。\n- centerline_x.csv / centerline_y.csv：39,195 行 × 100 点，原图局部像素坐标；行序与 quality_control.csv 一致。\n- quality_control.csv：原始文件名/时间/相机帧号、触边、画外坐标、掩膜内比例、突跳及区段边界。\n- centerlines.npz：合并后的 x、y、chunk_id。\n- chunks/：重叠区段的原始拟合输出和断点。\n\n使用阈值 5、rescale=0.5、Tscale=3、epoch_plus=1500；每约 3 帧参与优化，恢复到全部输入帧。不同区段基于重叠图像匹配中线方向，头尾生物学身份未确认。视频显示全部原始帧，不删除有质量问题的帧。BORDER/OUTSIDE/LOW_OVERLAP/JUMP 为启发式质量提示，有提示的帧不宜直接用于完整虫体姿态计算；没有提示不等于准确真值。\n\n输出视频按文件名时间范围匹配平均帧率，保留全部实际 TIFF 帧；缺失采集帧不伪造补齐，真实时间以视频文字和 CSV 为准。\n\n运行脚本：D:\\code\\wenlab\\WormTracer\\ir_test\\run_full.py，环境：仓库根目录 pixi.toml/pixi.lock。复现：pixi run python ir_test/run_full.py。\n',encoding='utf-8')
    progress('complete',completed=len(files),total=len(files),videos=[str(v['path']) for v in videos])

if __name__=='__main__':
    try:main()
    except Exception:
        if DEST.exists():(DEST/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
