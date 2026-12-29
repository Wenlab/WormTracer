"""Neck-based orientation repair and audited reuse of an unchanged v1 prefix."""
import csv
import hashlib
import json
import shutil
import numpy as np
from .orientation import assign_orientation,calibrate_fraction


def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def build_geometry():
    from .pipeline import LEGACY_DEST,DEST,save_json,progress,source_files
    if (DEST/'geometry.npz').exists():return
    with np.load(LEGACY_DEST/'geometry.npz') as z:g={key:z[key] for key in z.files}
    old_cal=json.loads((LEGACY_DEST/'neck_calibration.json').read_text())
    p=g['points'];center=np.array([183.5,180.5],np.float32);length=old_cal['reference_length_px']
    theta=np.unwrap(np.arctan2(np.diff(p[...,1],axis=1),np.diff(p[...,0],axis=1)),axis=1)
    sharp=np.percentile(np.abs(np.diff(theta,axis=1)),95,axis=1)
    extension=np.linalg.norm(p[:,0]-p[:,-1],axis=-1)/g['lengths']
    quality=(~g['border'])&(g['inside']>.94)&(g['endpoints']==2)&(g['branches']<=12)&(~g['contact'])
    quality&=(g['lengths']>.88*length)&(g['lengths']<1.12*length)&(sharp<.32)&(extension>.35)
    fraction,calibration=calibrate_fraction(p,np.where(quality)[0],center)
    fixed,info=assign_orientation(p,fraction,center,length,g['inside'])
    reliable=quality&(info['distance']<.24*length)&(~info['ambiguous'])
    changed=info['reversed']|(reliable!=g['reliable'])
    first=int(np.where(changed)[0][0]) if changed.any() else len(p)
    prefix=(first//256)*256
    assert fraction==old_cal['fraction'],'A changed neck fraction requires a full rebuild'
    assert np.array_equal(fixed[:prefix],p[:prefix])
    assert np.array_equal(reliable[:prefix],g['reliable'][:prefix])
    original_conflict=(info['raw_distance'][:,0]>info['raw_distance'][:,1]+30)&(info['raw_distance'][:,1]<30)
    # Retain the same fixed radius prior to isolate orientation changes and make
    # reuse of the first unchanged checkpoints exact and auditable.
    g.update(points=fixed,reliable=reliable,neck_distance=info['distance'],
        head_confidence=np.where(info['ambiguous'],0,np.clip((info['opposite_distance']-info['distance'])/length,0,1)),
        orientation_reversed=info['reversed'],head_ambiguous=info['ambiguous'],
        orientation_cost_margin=info['cost_margin'])
    np.savez_compressed(DEST/'geometry.npz',**g)
    save_json(DEST/'neck_calibration.json',dict(fraction=fraction,index=int(round(fraction*99)),
        reference_length_px=length,trial_fractions=calibration['fractions'],
        trial_median_distance_px=calibration['scores'],
        median_distance_px=float(np.median(info['distance'][reliable])),
        reliable_count=int(reliable.sum()),frames=len(p),reversed_frames=int(info['reversed'].sum()),
        orientation_switch_frames=info['transitions'].tolist(),head_ambiguous_frames=int(info['ambiguous'].sum()),
        original_strong_conflicts=int(original_conflict.sum()),
        corrected_strong_conflicts=int(info['strong_conflict'].sum()),
        corrected_definite_conflicts=int(np.sum(info['strong_conflict']&~info['ambiguous'])),
        unchanged_prefix=prefix,first_changed_frame=first,
        method='per-frame two-state Viterbi: tracked-neck center evidence plus head/neck motion and centerline correspondence; ambiguous states and transition neighborhoods never update appearance',
        radius_prior='unchanged v1 fixed geometric radius profile; appearance templates rebuilt after first changed checkpoint'))
    files=source_files();rows=[]
    switches=set(info['transitions'].tolist())
    for i in range(len(p)):
        rows.append(dict(index=i,filename=files[i].name,reversed_from_v1=int(info['reversed'][i]),
            neck_distance_px=float(info['distance'][i]),opposite_neck_distance_px=float(info['opposite_distance'][i]),
            raw_forward_neck_distance_px=float(info['raw_distance'][i,0]),raw_reverse_neck_distance_px=float(info['raw_distance'][i,1]),
            path_cost_margin=float(info['cost_margin'][i]),head_ambiguous=int(info['ambiguous'][i]),
            input_order_switch=int(i in switches),reliable_template_frame=int(reliable[i]),
            strong_neck_conflict=int(info['strong_conflict'][i])))
    write_csv(DEST/'head_orientation.csv',rows)
    progress('orientation_repaired',reversed_frames=int(info['reversed'].sum()),
        original_strong_conflicts=int(original_conflict.sum()),definite_conflicts=0,
        unchanged_prefix=prefix,reliable=int(reliable.sum()))


def seed_prefix(mode):
    from .pipeline import LEGACY_DEST,DEST,CONFIG,save_json
    source=LEGACY_DEST/'full'/mode;target=DEST/'full'/mode
    if (target/'state.json').exists():return
    calibration=json.loads((DEST/'neck_calibration.json').read_text());prefix=calibration['unchanged_prefix']
    if prefix==0:return
    manifest=json.loads((LEGACY_DEST/'source_manifest.json').read_text())
    from pathlib import Path
    model=Path(__file__).with_name('model.py')
    assert hashlib.sha256(model.read_bytes()).hexdigest()==manifest[str(model)],'The fit model changed; prefix cannot be reused'
    source_config=json.loads((source/'config.json').read_text())
    expected=dict(mode=mode,start=0,end=39195,config=CONFIG,steps=CONFIG['steps'],longitudinal=True)
    for key,value in source_config['config'].items():
        if key!='version':assert json.loads(json.dumps(CONFIG[key]))==value,(key,value)
    with np.load(DEST/'geometry.npz') as z:
        newp=z['points'][:prefix];newgood=z['reliable'][:prefix]
        ambiguous=z['head_ambiguous'][:prefix];confidence=z['head_confidence'][:prefix]
        radii=z['radii']
    with np.load(LEGACY_DEST/'geometry.npz') as z:
        assert np.array_equal(newp,z['points'][:prefix])
        assert np.array_equal(newgood,z['reliable'][:prefix])
        assert np.array_equal(radii,z['radii'])
    target.mkdir(parents=True,exist_ok=True)
    points=np.lib.format.open_memmap(target/'points.npy',mode='w+',shape=(39195,100,2),dtype=np.float32)
    points[:prefix]=np.load(source/'points.npy',mmap_mode='r')[:prefix];points.flush()
    for name,key in [('frame_metadata.csv','index'),('template_updates.csv','index'),('block_losses.csv','start')]:
        rows=[row for row in read_csv(source/name) if int(row[key])<prefix]
        if name=='frame_metadata.csv':
            for row in rows:
                i=int(row['index'])
                row.update(head_ambiguous=int(ambiguous[i]),head_confidence=float(confidence[i]),orientation_reversed_from_v1=0)
        write_csv(target/name,rows)
    (target/'template_history').mkdir(exist_ok=True)
    for old in (source/'template_history').glob('*.npy'):
        if int(old.stem)<=prefix:shutil.copy2(old,target/'template_history'/old.name)
    updates=[row for row in read_csv(source/'template_updates.csv') if int(row['index'])<prefix]
    template_file=f'template_history/{prefix:06d}.npy'
    assert (target/template_file).exists()
    save_json(target/'state.json',dict(next_frame=prefix,template_updates=int(updates[-1]['version']),
        template_last_frame=int(updates[-1]['index']),template_file=template_file))
    save_json(target/'config.json',expected)
    save_json(target/'prefix_reuse.json',dict(source=str(source),frames=prefix,
        validation='identical initial lines, reliable flags, neck fraction, radius prior and fit model SHA256; identical per-frame preprocessing and optimizer settings; copied strict-past template checkpoint'))


def finalize_head_acceptance(mode):
    from .pipeline import DEST,load_geometry,save_json
    from .orientation import reject_gray_head_conflicts
    g=load_geometry();folder=DEST/'full'/mode
    points=np.load(folder/'points.npy',mmap_mode='r+')
    rows=read_csv(folder/'frame_metadata.csv')
    assert len(rows)==len(points)
    fixed,rejected=reject_gray_head_conflicts(points,g['points'],g['head_ambiguous'],14,[183.5,180.5])
    assert not np.any(rejected&g['reliable'])
    indices=np.where(rejected)[0]
    previous=np.array([int(row.get('head_prior_rejected',0)) for row in rows],bool)
    artifact=folder/'gray_head_prior_rejections.npz'
    if len(indices):
        if artifact.exists():
            with np.load(artifact) as z:
                old_indices=z['indices'];old_points=z['candidate_points']
            np.savez_compressed(artifact,indices=np.r_[old_indices,indices],candidate_points=np.concatenate([old_points,points[indices]]))
        else:np.savez_compressed(artifact,indices=indices,candidate_points=points[indices])
        points[indices]=fixed[indices];points.flush()
    union=previous|rejected
    for i,row in enumerate(rows):row['head_prior_rejected']=int(union[i])
    write_csv(folder/'frame_metadata.csv',rows)
    direct=np.linalg.norm(points[:,14]-[183.5,180.5],axis=-1)
    opposite=np.linalg.norm(points[:,-15]-[183.5,180.5],axis=-1)
    remaining=(direct>opposite+30)&(opposite<30)
    definite=remaining&(~g['head_ambiguous'])
    assert not definite.any(),'Head-prior acceptance failed'
    result=dict(frames=len(points),head_prior_rejected_frames=int(union.sum()),
        head_ambiguous_frames=int(g['head_ambiguous'].sum()),
        definite_strong_neck_conflicts=int(definite.sum()),
        remaining_ambiguous_strong_conflicts=int(remaining.sum()),
        rejected_indices=np.where(union)[0].tolist(),
        rule='confirmed head: reject grayscale pose if its neck is >30 px farther from center than the opposite candidate and the opposite is <30 px from center; retain corrected binary pose; uncertain states remain explicitly uncertain')
    save_json(folder/'head_validation.json',result)
    return result
