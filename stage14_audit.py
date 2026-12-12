import json,hashlib,sys
from pathlib import Path
import numpy as np

def main(root):
 root=Path(root); rows=[]
 for p in sorted(root.glob('14A_*_seed100/training.json')):
  rows.append(json.loads(p.read_text()))
 out={'found_training_reports':len(rows),'reports':rows,'sealed_test_pixels_read':0}
 (root/'stage14_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
 print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main(sys.argv[1])
