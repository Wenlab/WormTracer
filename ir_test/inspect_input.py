from pathlib import Path
import ast, json, hashlib, csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ir_test'
DATA = Path(r'D:\data\20260824\w5\session_20260824_182149\image_20260824_182329')
SOURCE = ROOT.parent / 'IRAnalyze/ir_analysis/algorithm.py'
text = SOURCE.read_text(encoding='utf-8-sig')
node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'preprocess_frame')
source = ast.get_source_segment(text, node)
(OUT / 'preprocess_snapshot.py').write_text('from typing import Optional, List, Dict\nimport cv2\nimport numpy as np\n\n' + source + '\n', encoding='utf-8')
ns = dict(np=np, cv2=cv2, Optional=Optional, List=List, Dict=Dict)
exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), ns)
preprocess = ns['preprocess_frame']
files = sorted(DATA.glob('*.tiff'))
indices = np.linspace(0,len(files)-1,100,dtype=int)
rows=[]
thresholds=[3,5,8,12,18]
samples=[]
for j,idx in enumerate(indices):
    raw=cv2.imread(str(files[idx]),cv2.IMREAD_UNCHANGED)
    result=preprocess(raw, threshold=5, enabled_methods=[])
    top=result['top_hat']
    for th in thresholds:
        _,mask=cv2.threshold(top,th,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        n,labels,stats,cents=cv2.connectedComponentsWithStats(mask)
        order=np.argsort(stats[1:,4])[::-1]+1
        area=int(stats[order[0],4]) if len(order) else 0
        frac=area / max(1,int(np.count_nonzero(mask)))
        rows.append(dict(index=int(idx),file=files[idx].name,threshold=th,area=area,largest_fraction=frac,components=n-1))
    if j in [0,20,40,60,80,99]:
        samples.append((int(idx),raw,result))
with (OUT/'threshold_scan.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(len(samples),len(thresholds)+2,figsize=(18,15),constrained_layout=True)
for i,(idx,raw,res) in enumerate(samples):
    panels=[raw,res['top_hat']]
    titles=[f'Raw #{idx}','Top-hat']
    for th in thresholds:
        _,mask=cv2.threshold(res['top_hat'],th,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        panels.append(mask);titles.append(f'threshold={th}')
    for ax,img,title in zip(axes[i],panels,titles):
        ax.imshow(img,cmap='gray');ax.set_title(title);ax.axis('off')
fig.savefig(OUT/'preprocess_comparison.png',dpi=120);plt.close(fig)
info=dict(source=str(DATA),count=len(files),first=files[0].name,last=files[-1].name,shape=raw.shape,dtype=str(raw.dtype),range=[int(raw.min()),int(raw.max())],preprocess_source=str(SOURCE),source_sha256=hashlib.sha256(text.encode()).hexdigest())
(OUT/'input_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print(json.dumps(info,indent=2))
for th in thresholds:
    rr=[r for r in rows if r['threshold']==th]
    print(th,'area q=',np.percentile([r['area'] for r in rr],[0,25,50,75,100]),'fraction median=',np.median([r['largest_fraction'] for r in rr]))
