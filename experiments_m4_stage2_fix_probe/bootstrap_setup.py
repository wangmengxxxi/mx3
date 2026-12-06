"""One-time isolated workspace creation; run before any experiment."""
import os,sys,json,time,hashlib,shutil
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'experiments_option1_confirm'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
if __name__=='__main__':
    assert not (HERE/'protected_before.json').exists()
    protected=sorted(p.name for p in ROOT.iterdir() if p.is_dir() and (p.name in ['code','datasets'] or p.name.startswith('experiments_')) and p!=HERE)
    before={p.relative_to(ROOT).as_posix():sha(p) for d in protected for p in sorted((ROOT/d).rglob('*')) if p.is_file()}
    (HERE/'protected_before.json').write_text(json.dumps(before,indent=2),encoding='utf-8')
    (HERE/'session.json').write_text(json.dumps(dict(start_unix=time.time(),protected=protected,files=len(before)),indent=2),encoding='utf-8')
    for name in ['models.py','inherited_models.py','data.py','protocol.py','augmentation.py','ctf_adapter.py']:
        shutil.copyfile(BASE/name,HERE/name)
    shutil.copytree(BASE/'vendor',HERE/'vendor')
    shutil.copyfile(BASE/'run_experiment.py',HERE/'legacy_runner.py')
    for d in ['data_cache','smoke','runs/audit','runs/cache','runs/registry','runs/scores','runs/diagnostics','runs/memberships','runs/tables']:(HERE/d).mkdir(parents=True,exist_ok=True)
    print('SNAPSHOT',len(before),'files',flush=True)
