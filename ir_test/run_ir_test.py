"""Benchmark upstream WormTracer on IRAnalyze-preprocessed real IR clips."""
from pathlib import Path
import os
os.environ.setdefault('MPLBACKEND','Agg')
import argparse,csv,json,random,time,traceback,subprocess
import cv2,numpy as np,torch,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from preprocess_snapshot import preprocess_frame
from WormTracer import wt
from WormTracer.functions import get_skeleton

ROOT=Path(__file__).resolve().parent
DATA=Path(json.loads((ROOT/'input_info.json').read_text())['source'])

def largest(mask):
    n,l,s,c=cv2.connectedComponentsWithStats(mask)
    if n<=1:raise ValueError('empty foreground')
    return np.uint8(l==(1+np.argmax(s[1:,4])))*255

def stats(x,y,masks):
    pts=np.stack([x,y],axis=-1)
    lengths=np.linalg.norm(np.diff(pts,axis=1),axis=2).sum(1)
    inside=[];outside=[]
    for pp,mask in zip(pts,masks):
        d=cv2.distanceTransform(255-mask,cv2.DIST_L2,5)
        xx=np.clip(np.rint(pp[:,0]).astype(int),0,mask.shape[1]-1)
        yy=np.clip(np.rint(pp[:,1]).astype(int),0,mask.shape[0]-1)
        valid=(pp[:,0]>=0)&(pp[:,0]<mask.shape[1])&(pp[:,1]>=0)&(pp[:,1]<mask.shape[0])
        ds=d[yy,xx]
        ds=np.maximum(ds,np.sqrt((pp[:,0]-np.clip(pp[:,0],0,mask.shape[1]-1))**2+(pp[:,1]-np.clip(pp[:,1],0,mask.shape[0]-1))**2))
        inside.append(float(np.mean((mask[yy,xx]>0)&valid)))
        outside.append(float(np.max(ds)))
    delta=np.minimum(np.linalg.norm(pts[1:]-pts[:-1],axis=2).mean(1),np.linalg.norm(pts[1:,::-1]-pts[:-1],axis=2).mean(1))
    return dict(length_median=float(np.median(lengths)),length_cv=float(np.std(lengths)/np.mean(lengths)),length_min=float(lengths.min()),length_max=float(lengths.max()),inside_mean=float(np.mean(inside)),inside_p05=float(np.percentile(inside,5)),max_outside_px=float(np.max(outside)),frame_step_median=float(np.median(delta)),frame_step_p95=float(np.percentile(delta,95))),lengths,np.array(inside)

def run_clip(clip,files):
    name=clip['name'];work=ROOT/name;work.mkdir(exist_ok=True)
    selected=files[clip['start']:clip['start']+clip['count']]
    masks=[];rows=[];raws=[]
    for local,file in enumerate(selected):
        raw=cv2.imread(str(file),0)
        mask=largest(preprocess_frame(raw,clip['threshold'],[])['binary'])
        edge=bool(np.any(mask[:2]) or np.any(mask[-2:]) or np.any(mask[:,:2]) or np.any(mask[:,-2:]))
        rows.append(dict(local_index=local,source_index=clip['start']+local,filename=file.name,border_contact=int(edge),area=int(np.count_nonzero(mask))))
        masks.append(mask);raws.append(raw)
    with (work/'frame_map.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    binary=work/'binary.tif'
    images=[Image.fromarray(m) for m in masks]
    images[0].save(binary,save_all=True,append_images=images[1:],compression='tiff_deflate')
    params=yaml.safe_load((ROOT.parent/'demo/config.yaml').read_text(encoding='utf-8-sig'))
    params.update(rescale=0.5,Tscale=3,speed=0.1,epoch_plus=1500,SaveCenterlinedWormsSerial=False,SaveCenterlinedWormsMovie=False,SaveCenterlinedWormsMultitiff=False)
    config=work/'config.yaml';config.write_text(yaml.safe_dump(params),encoding='utf-8')
    outroot=work/'outputs';outroot.mkdir(exist_ok=True)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(8)
    plt.show=lambda *a,**k:plt.close('all')
    print(f'BEGIN {name}: {len(selected)} frames threshold={clip["threshold"]}',flush=True)
    before=set(outroot.iterdir());t=time.perf_counter()
    wt.run(str(config),str(binary),str(outroot))
    elapsed=time.perf_counter()-t
    out,=set(outroot.iterdir())-before
    x=np.loadtxt(next(out.glob('*_x.csv')),delimiter=',');y=np.loadtxt(next(out.glob('*_y.csv')),delimiter=',')
    assert x.shape==y.shape==(len(selected),100)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    optimized,lens,inside=stats(x,y,masks)
    # Compare with WormTracer's own skeleton-only initialization at the same resolution.
    bx=[];by=[]
    for mask in masks:
        small=cv2.resize(mask,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_NEAREST)
        xx,yy=get_skeleton(small,100);bx.append(xx/0.5);by.append(yy/0.5)
    bx=np.array(bx);by=np.array(by)
    baseline,blens,binside=stats(bx,by,masks)
    np.savez_compressed(work/'centerlines.npz',x=x,y=y,skeleton_x=bx,skeleton_y=by)
    # Both columns use identical source frames and all coordinates are original-image pixels.
    movie=work/'comparison.mp4'
    height,width=raws[0].shape
    writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*'mp4v'),30,(width*3,height+40))
    assert writer.isOpened()
    for i,(raw,mask) in enumerate(zip(raws,masks)):
        left=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR);mid=left.copy();right=cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)
        cv2.polylines(left,[np.rint(np.c_[bx[i],by[i]]).astype(np.int32)],False,(255,255,0),1,cv2.LINE_AA)
        for panel in [mid,right]:
            cv2.polylines(panel,[np.rint(np.c_[x[i],y[i]]).astype(np.int32)],False,(0,0,255),1,cv2.LINE_AA)
            cv2.circle(panel,tuple(np.rint([x[i,0],y[i,0]]).astype(int)),3,(0,255,0),-1)
        canvas=np.zeros((height+40,width*3,3),np.uint8)
        canvas[40:]=np.hstack([left,mid,right])
        labels=['Skeleton only','WormTracer on raw','WormTracer on mask']
        for j,label in enumerate(labels):cv2.putText(canvas,label,(j*width+8,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(canvas,f'frame={clip["start"]+i} edge={rows[i]["border_contact"]}',(8,34),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    # Re-encode for browser playback with H.264.
    final=work/'comparison_h264.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(movie),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(final)],check=True)
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,constrained_layout=True)
    axes[0].plot(blens,label='Skeleton only');axes[0].plot(lens,label='WormTracer');axes[0].set_ylabel('Length (px)');axes[0].legend()
    axes[1].plot(binside,label='Skeleton only');axes[1].plot(inside,label='WormTracer');axes[1].set_ylabel('Points inside mask');axes[1].set_xlabel('Local frame');axes[1].legend()
    fig.savefig(work/'metrics.png',dpi=130);plt.close(fig)
    if name.startswith('bend'):indices=[150,450,750,900,1050,1350]
    else:indices=np.linspace(0,len(raws)-1,6,dtype=int).tolist()
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for ax,i in zip(axes.flat,indices):
        ax.imshow(raws[i],cmap='gray');ax.plot(bx[i],by[i],c='cyan',lw=1,label='Skeleton')
        ax.plot(x[i],y[i],c='red',lw=1,label='WormTracer');ax.set_title(f'#{clip["start"]+i} border={rows[i]["border_contact"]}');ax.axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.savefig(work/'preview.png',dpi=130);plt.close(fig)
    summary=dict(**clip,elapsed_seconds=round(elapsed,2),output=str(out),border_fraction=float(np.mean([r['border_contact'] for r in rows])),wormtracer=optimized,skeleton=baseline,movie=str(final),params=params)
    (work/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('DONE',name,json.dumps(summary),flush=True)
    torch.cuda.empty_cache()
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',default='');args=parser.parse_args()
    clips=json.loads((ROOT/'clips.json').read_text());files=sorted(DATA.glob('*.tiff'))
    for clip in clips:
        if args.only and clip['name'] not in args.only.split(','):continue
        try:run_clip(clip,files)
        except Exception:
            traceback.print_exc();(ROOT/clip['name']/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            raise
if __name__=='__main__':main()
