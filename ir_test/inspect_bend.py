import csv
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocess_snapshot import preprocess_frame
from inspect import signature
root=Path(__file__).resolve().parent
files=sorted(Path(r'D:\data\20260824\w5\session_20260824_182149\image_20260824_182329').glob('*.tiff'))
indices=list(range(17550,19351,150))
fig,axes=plt.subplots(3,5,figsize=(15,9),constrained_layout=True)
for ax,idx in zip(axes.flat,indices):
    im=cv2.imread(str(files[idx]),0)
    ax.imshow(im,cmap='gray');ax.set_title(str(idx));ax.axis('off')
for ax in axes.flat[len(indices):]:ax.axis('off')
fig.savefig(root/'bend_context.png',dpi=110)
rows=list(csv.DictReader((root/'timeline_scan.csv').open()))
for r in rows:
    if 17300<int(r['index'])<19500 and int(r['index'])%150==0:print(r['index'],r['edge'],r['compactness'],r['endpoints'])
