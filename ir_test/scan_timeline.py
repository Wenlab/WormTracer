from pathlib import Path
import csv,json
import cv2,numpy as np
from skimage.morphology import skeletonize
from preprocess_snapshot import preprocess_frame
ROOT=Path(__file__).resolve().parent
DATA=Path(json.loads((ROOT/'input_info.json').read_text())['source'])
files=sorted(DATA.glob('*.tiff'))
rows=[]
for idx in range(0,len(files),30):
    raw=cv2.imread(str(files[idx]),0)
    mask=preprocess_frame(raw,5,[])['binary']
    n,l,s,c=cv2.connectedComponentsWithStats(mask)
    label=1+np.argmax(s[1:,4]);mask=np.uint8(l==label)*255
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    co=max(contours,key=cv2.contourArea)
    area=cv2.contourArea(co);perim=cv2.arcLength(co,True)
    sk=skeletonize(mask>0).astype(np.uint8)
    degree=cv2.filter2D(sk,cv2.CV_16S,np.ones((3,3),np.int16))-sk
    edge=bool(np.any(mask[:2]) or np.any(mask[-2:]) or np.any(mask[:,:2]) or np.any(mask[:,-2:]))
    rows.append(dict(index=idx,file=files[idx].name,area=area,edge=int(edge),compactness=4*np.pi*area/max(perim**2,1),endpoints=int(np.sum((sk==1)&(degree==1))),cx=float(c[label,0]),cy=float(c[label,1])))
with (ROOT/'timeline_scan.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
free=[r for r in rows if not r['edge'] and r['area']>3500]
print('samples',len(rows),'edge fraction',np.mean([r['edge'] for r in rows]))
print('most compact:')
for r in sorted(free,key=lambda r:r['compactness'],reverse=True)[:12]:print(r)
# Select a high-curvature region with at least 80% complete-body sampled frames in its 20s context.
candidates=[]
for r in free:
    window=[q for q in rows if abs(q['index']-r['index'])<=300]
    if np.mean([q['edge'] for q in window])<=0.2:
        candidates.append(r)
best=max(candidates,key=lambda r:r['compactness'])
clips=[dict(name='normal',start=0,count=300,threshold=5),dict(name='bend',start=max(0,best['index']-300),count=600,threshold=5),dict(name='bend_th8',start=max(0,best['index']-300),count=600,threshold=8),dict(name='edge',start=len(files)-300,count=300,threshold=5)]
(ROOT/'clips.json').write_text(json.dumps(clips,indent=2),encoding='utf-8')
print('selected',clips)
