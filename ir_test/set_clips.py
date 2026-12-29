import json
from pathlib import Path
p=Path('ir_test/clips.json');clips=json.loads(p.read_text())
for c in clips:
    if c['name'].startswith('bend'):c.update(start=17550,count=1651)
p.write_text(json.dumps(clips,indent=2))
