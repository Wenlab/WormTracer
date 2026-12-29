from pathlib import Path
import json
import cv2,numpy as np
root=Path(r'D:\data\WormTracer_results\w5_20260824_182329')
source=Path(json.loads((root/'input_config.json').read_text())['source'])
files=sorted(source.glob('*.tiff'))
indices=[0,4500,9000,13500,18450,22500,27000,34980,39194]
cap=cv2.VideoCapture(str(root/'full_centerline.mp4'))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(files)
frames=[];checks=[]
for i in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read();assert ok,i
    raw=cv2.imread(str(files[i]),0)
    pixels=frame[48:]
    neutral=(pixels.max(2).astype(int)-pixels.min(2).astype(int))<15
    delta=np.abs(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY).astype(float)-raw)
    mae=float(delta[neutral].mean())
    checks.append(dict(index=i,decoded=True,unannotated_pixel_MAE=mae))
    assert mae<5,(i,mae)
    frames.append(frame)
cap.release()
contact=np.vstack([np.hstack(frames[j:j+3]) for j in range(0,9,3)])
cv2.imwrite(str(root/'video_preview.jpg'),contact)
(root/'visual_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
