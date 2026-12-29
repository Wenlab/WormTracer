"""Checkpointed four-mode full-recording grayscale WormTracer experiment.

Run from repository root: pixi run python -m grayscale.pipeline --stage all
Raw TIFFs and upstream results are read-only. Each difficult input frame is fitted
at native spatial resolution (no temporal interpolation in grayscale refinement).
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from .preprocessing import MODES, foreground, binary, threshold_gray, sobel
from .model import AdaptiveTemplate, straighten, resample, fit_block
from .orientation import assign_orientation,calibrate_fraction

SOURCE = Path(r'D:\data\20260824\w5\session_20260824_182149\image_20260824_182329')
BASE = Path(r'D:\data\WormTracer_results\w5_20260824_182329')
LEGACY_DEST = Path(r'D:\data\WormTracer_results\w5_20260824_182329_grayscale')
DEST = Path(r'D:\data\WormTracer_results\w5_20260824_182329_grayscale_v2')
CONFIG = dict(version=2, modes=MODES, binary_threshold=5, gray_thresholds=[2,5],
              plot_n=100, strip_width=49, strip_extent=1.6, template_alpha=.03,
              block=32, pixels=768, steps=100, learning_rate=.025, seed=123,
              spatial_scale=1., temporal_scale=1, offline_pose=True,
              chronological_template=True, reliable_template_update_only=True,
              head_orientation='neck_sequence_viterbi',orientation_ambiguity_margin=15)


def save_json(path, data):
    temp = path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def progress(stage, **kw):
    value = dict(stage=stage, updated=time.strftime('%Y-%m-%dT%H:%M:%S'), **kw)
    save_json(DEST/'progress.json', value)
    if 'mode' in kw:
        save_json(DEST/f'progress_{kw.get("label","full")}_{kw["mode"]}.json',value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def source_files():
    return sorted(SOURCE.glob('*.tiff'))


def prepare():
    DEST.mkdir(parents=True, exist_ok=True)
    files = source_files()
    meta = json.loads((BASE/'input_config.json').read_text())
    assert meta['source'] == str(SOURCE) and meta['frames'] == len(files)
    assert meta['threshold'] == 5 and len(files) == 39195
    identity = dict(source=str(SOURCE), count=len(files), first=files[0].name,
                    last=files[-1].name, config=CONFIG,
                    binary_baseline_sha256=hashlib.sha256((BASE/'centerlines.npz').read_bytes()).hexdigest())
    identity = json.loads(json.dumps(identity))
    if (DEST/'input_config.json').exists():
        assert json.loads((DEST/'input_config.json').read_text()) == identity, 'Checkpoint identity differs'
    else:
        save_json(DEST/'input_config.json', identity)
    shared=json.loads((LEGACY_DEST/'input_config.json').read_text())
    assert all(shared[k]==identity[k] for k in ['source','count','first','last','binary_baseline_sha256'])
    completed=json.loads((LEGACY_DEST/'cache_progress.json').read_text())
    assert completed['completed']==len(files)
    for key in ['raw','tophat','sobel']:
        cache=np.load(LEGACY_DEST/f'{key}.npy',mmap_mode='r')
        assert cache.shape==(len(files),362,368) and cache.dtype==np.uint8
    save_json(DEST/'cache_progress.json',dict(completed=len(files),count=len(files),shared_readonly_cache=str(LEGACY_DEST)))
    progress('cache_reused',completed=len(files),total=len(files))
    return files


def load_cache():
    return {key: np.load(LEGACY_DEST/f'{key}.npy', mmap_mode='r') for key in ['raw','tophat','sobel']}


def load_geometry():
    # NpzFile.__getitem__ decompresses on every access; materialize small geometry
    # arrays once, rather than accidentally re-decoding a full sequence per frame.
    with np.load(DEST/'geometry.npz') as archive:
        return {key:archive[key] for key in archive.files}


def image_for(cache, mode, i):
    if mode=='raw': return np.asarray(cache['raw'][i])
    if mode=='tophat5_sobel': return np.asarray(cache['sobel'][i])
    return threshold_gray(cache['tophat'][i], 2 if mode=='tophat2' else 5)


def geometry():
    from .rebuild import build_geometry
    return build_geometry()


def choose_pixels(mask, initial, count, rng):
    """Fixed image-space pixels cover interior, boundary and local background equally."""
    h,w=mask.shape
    fg=mask>0
    dilated=cv2.dilate(mask,np.ones((13,13),np.uint8))>0
    eroded=cv2.erode(mask,np.ones((5,5),np.uint8))>0
    pools=[np.argwhere(eroded),np.argwhere(dilated&~eroded)]
    # Local background; raw mode retains its input illumination rather than top-hat processing.
    wide=cv2.dilate(mask,np.ones((35,35),np.uint8))>0
    pools.append(np.argwhere(wide&~dilated))
    quotas=[count//2,count//3,count-count//2-count//3]
    chosen=[]
    for pool, quota in zip(pools,quotas):
        if not len(pool): pool=np.argwhere(np.ones_like(fg))
        chosen.append(pool[rng.choice(len(pool),quota,replace=len(pool)<quota)])
    return np.concatenate(chosen)[:,::-1].copy().astype(np.float32)


def raw_background(raw, mask):
    """Nuisance illumination in RAW renderer only; target pixels are never subtracted.

    Fit a quadratic to outside-worm pixels. This is a rendering parameter estimate,
    not the top-hat preprocessing used in the other three experimental conditions.
    """
    h,w=raw.shape
    yy,xx=np.mgrid[0:h:8,0:w:8]
    eligible=cv2.dilate(mask,np.ones((19,19),np.uint8))[yy,xx]==0
    x=(xx[eligible]-w/2)/w; y=(yy[eligible]-h/2)/h
    design=np.stack([x*0+1,x,y,x*x,x*y,y*y],-1)
    values=raw[yy[eligible],xx[eligible]].astype(float)/255
    coef=np.linalg.lstsq(design,values,rcond=None)[0] if len(values)>10 else np.array([float(raw.mean()/255),0,0,0,0,0])
    return coef


def evaluate_background(coef, xy, shape):
    h,w=shape; x=(xy[...,0]-w/2)/w; y=(xy[...,1]-h/2)/h
    return np.stack([x*0+1,x,y,x*x,x*y,y*y],-1)@coef


def run_mode(mode, start=0, end=None, label='full', steps=None, longitudinal=True):
    if label=='full' and start==0:
        from .rebuild import seed_prefix
        seed_prefix(mode)
    cache=load_cache(); masks=np.load(BASE/'binary_masks.npy',mmap_mode='r')
    geom=load_geometry(); initial=geom['points']; good=geom['reliable']
    n,h,w=masks.shape; end=n if end is None else end
    neck=json.loads((DEST/'neck_calibration.json').read_text())['fraction']
    folder=DEST/label/mode; folder.mkdir(parents=True,exist_ok=True)
    run_config=dict(mode=mode,start=start,end=end,config=CONFIG,steps=steps or CONFIG['steps'],longitudinal=longitudinal)
    cfg=folder/'config.json'
    if cfg.exists(): assert json.loads(cfg.read_text())==json.loads(json.dumps(run_config))
    else: save_json(cfg,run_config)
    output=folder/'points.npy'
    result=np.lib.format.open_memmap(output,mode='r+' if output.exists() else 'w+',
                                    shape=(end-start,100,2),dtype=np.float32)
    state_path=folder/'state.json'; state=json.loads(state_path.read_text()) if state_path.exists() else None
    template=AdaptiveTemplate(alpha=CONFIG['template_alpha'])
    begin=start
    if state:
        begin=state['next_frame']; template.updates=state['template_updates']; template.last_frame=state['template_last_frame']
        if template.updates: template.image=np.load(folder/state['template_file'])
        # Drop any uncommitted journal tail after an interrupted checkpoint.
        for filename,key in [('frame_metadata.csv','index'),('template_updates.csv','index'),('block_losses.csv','start')]:
            log=folder/filename
            if log.exists():
                with log.open(newline='',encoding='utf-8') as f: entries=list(csv.DictReader(f))
                entries=[r for r in entries if int(r[key])<begin]
                if entries:
                    with log.open('w',newline='',encoding='utf-8') as f:
                        writer=csv.DictWriter(f,fieldnames=entries[0]);writer.writeheader();writer.writerows(entries)
    # For a pilot starting mid-recording, replay only earlier reliable frames.
    if begin==start and start>0:
        warm=np.where(good[:start])[0][-400:]
        for i in warm:
            strip,_=straighten(image_for(cache,mode,i),initial[i],geom['radii'])
            template.update(strip,int(i),True)
    rows=[]; events=[]; records=[]; started=time.perf_counter()
    for a in range(begin,end,CONFIG['block']):
        b=min(a+CONFIG['block'],end)
        textures=[]; pixels=[]; values=[]; backgrounds=[]; reliable=good[a:b].copy()
        versions=[]; last_updates=[]; uninitialized=[]; binary_values=[]; saturated_values=[]
        for i in range(a,b):
            image=image_for(cache,mode,i)
            snapshot=template.snapshot()
            # Template at frame i is captured BEFORE frame i can update it.
            versions.append(template.updates); last_updates.append(template.last_frame)
            no_template=snapshot is None
            uninitialized.append(no_template)
            if no_template:
                snapshot=np.zeros((100,CONFIG['strip_width']),np.float32)
                reliable[i-a]=True  # flagged fallback to binary; never use future appearance
            textures.append(snapshot)
            xy=choose_pixels(masks[i],initial[i],CONFIG['pixels'],np.random.default_rng(CONFIG['seed']+i))
            pixels.append(xy)
            values.append(image[xy[:,1].astype(int),xy[:,0].astype(int)].astype(np.float32)/255)
            binary_values.append((masks[i][xy[:,1].astype(int),xy[:,0].astype(int)]>0).astype(np.float32))
            saturated_values.append((cache['raw'][i][xy[:,1].astype(int),xy[:,0].astype(int)]>=254).astype(np.float32))
            if mode=='raw':
                coef=raw_background(image,masks[i]); backgrounds.append(evaluate_background(coef,xy,(h,w)))
            else: backgrounds.append(np.zeros(len(xy),np.float32))
            if good[i]:
                strip,_=straighten(image,initial[i],geom['radii'])
                template.update(strip,i,True)
                events.append([i,template.updates])
        t=time.perf_counter()
        fit_initial=initial[a:b]
        # One-frame overlap anchors the left seam to the preceding optimized output.
        # Future pose information is available inside each block and in the offline baseline.
        has_overlap=a>start
        if has_overlap:
            fit_initial=np.concatenate([np.asarray(result[a-start-1:a-start]),fit_initial])
            reliable=np.r_[True,reliable]
            pixels.insert(0,pixels[0]);values.insert(0,values[0]);textures.insert(0,textures[0])
            backgrounds.insert(0,backgrounds[0]);binary_values.insert(0,binary_values[0]);saturated_values.insert(0,saturated_values[0])
        points,record=fit_block(fit_initial,reliable,np.asarray(pixels),np.asarray(values),
                         np.asarray(textures),geom['radii'],np.asarray(backgrounds),neck,
                         [(w-1)/2,(h-1)/2],steps=steps or CONFIG['steps'],
                         lr=CONFIG['learning_rate'],longitudinal_texture=longitudinal,
                         binary_observed=np.asarray(binary_values),saturated=np.asarray(saturated_values))
        if has_overlap:
            points=points[1:];reliable=reliable[1:]
        result[a-start:b-start]=points
        record.update(start=a,end=b,elapsed_seconds=time.perf_counter()-t)
        records.append(record)
        for j,i in enumerate(range(a,b)):
            rows.append(dict(index=i,reliable_binary=int(good[i]),gray_optimized=int(not reliable[j]),
              template_version=versions[j],template_last_frame=last_updates[j],
              no_template_fallback=int(uninitialized[j]),border_contact=int(geom['border'][i]),
              self_contact=int(geom['contact'][i]),saturation_fraction=float(geom['saturation'][i]),
              head_confidence=float(geom['head_confidence'][i]),
              head_ambiguous=int(geom['head_ambiguous'][i]),
              orientation_reversed_from_v1=int(geom['orientation_reversed'][i])))
        if (b-start)%256==0 or b==end:
            result.flush()
            # State is committed only after all dependent checkpoint files are flushed.
            template_file=f'template_history/{b:06d}.npy'
            (folder/'template_history').mkdir(exist_ok=True)
            if template.image is not None: np.save(folder/template_file,template.image)
            append_csv(folder/'frame_metadata.csv',rows);rows=[]
            append_csv(folder/'template_updates.csv',[dict(index=e[0],version=e[1]) for e in events]);events=[]
            append_csv(folder/'block_losses.csv',records);records=[]
            save_json(state_path,dict(next_frame=b,template_updates=template.updates,template_last_frame=template.last_frame,template_file=template_file))
            progress('fit',mode=mode,label=label,completed=b-start,total=end-start,
                       template_updates=template.updates,elapsed_seconds=round(time.perf_counter()-started,1))
    if end==begin:
        if label=='full' and start==0:
            from .rebuild import finalize_head_acceptance
            finalize_head_acceptance(mode)
        return
    assert np.isfinite(result).all()
    if label=='full' and start==0:
        from .rebuild import finalize_head_acceptance
        finalize_head_acceptance(mode)
    if template.image is not None: np.save(folder/'template.npy',template.image)
    save_json(folder/'completed.json',dict(frames=end-start,start=start,end=end,
        elapsed_this_invocation_seconds=time.perf_counter()-started,template_updates=template.updates,
        output=str(output),spatial_resolution=[h,w],temporal_interpolation=False))


def append_csv(path, rows):
    if not rows: return
    exists=path.exists()
    if exists:
        with path.open(newline='',encoding='utf-8') as f: fields=next(csv.reader(f))
    else: fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if not exists: writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','geometry','pilot','ablation','fit','all'],default='all')
    parser.add_argument('--modes',default=','.join(MODES))
    parser.add_argument('--pilot-start',type=int,default=17550)
    parser.add_argument('--pilot-end',type=int,default=19350)
    parser.add_argument('--steps',type=int)
    args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(4);torch.manual_seed(CONFIG['seed'])
    if not torch.cuda.is_available(): raise RuntimeError('This full experiment requires CUDA')
    if args.stage in ['prepare','all']: prepare()
    if args.stage in ['geometry','all']: geometry()
    if args.stage in ['pilot','ablation','fit','all']:
        for mode in args.modes.split(','):
            if mode not in MODES: raise ValueError(mode)
            if args.stage in ['pilot','ablation']:
                run_mode(mode,args.pilot_start,args.pilot_end,args.stage,steps=args.steps,
                         longitudinal=args.stage!='ablation')
            else: run_mode(mode,steps=args.steps)
    progress('complete',stage_requested=args.stage)


if __name__=='__main__':
    try: main()
    except Exception:
        import traceback
        if DEST.exists(): (DEST/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
