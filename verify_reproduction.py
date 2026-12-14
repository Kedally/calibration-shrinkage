"""Compare complete scientific records; ignore elapsed time and GPU memory."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('reference', type=Path)
parser.add_argument('reproduced', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
a = json.loads(args.reference.read_text(encoding='utf-8'))
b = json.loads(args.reproduced.read_text(encoding='utf-8'))
ignored = {'seconds','stats_seconds','factor_seconds','elapsed_seconds','peak_gpu_mib'}
errors = []
diffs = []
count = 0

def compare(x, y, path='root'):
    global count
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x)-ignored != set(y)-ignored:
            errors.append(path + ': key mismatch')
        for k in (set(x)&set(y))-ignored:
            compare(x[k], y[k], path+'.'+k)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x)!=len(y): errors.append(path+': length mismatch')
        for i,(u,v) in enumerate(zip(x,y)): compare(u,v,f'{path}[{i}]')
    elif isinstance(x, float) and isinstance(y, (float,int)):
        count += 1
        delta = abs(x-y); diffs.append(delta)
        if not delta <= 1e-6: errors.append(f'{path}: difference {delta}')
    else:
        count += 1
        if x!=y: errors.append(path+': value mismatch')

for data in (a,b):
    if data.get('status')!='completed' or len(data.get('rows',[]))!=36 or len(data.get('final',[]))!=6:
        errors.append('Incomplete experiment')
compare(a,b)
result = dict(passed=not errors, tolerance=1e-6, compared_values=count,
              max_absolute_float_difference=max(diffs,default=0), ignored_fields=sorted(ignored),
              errors=errors, reference=str(args.reference), reproduced=str(args.reproduced))
args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
raise SystemExit(0 if result['passed'] else 1)
