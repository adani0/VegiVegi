"""Shared paths and output helpers for the six M1 -> M2 code steps."""
from pathlib import Path
import sys,json,math,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'model_results/m2_workflow'
sys.path.insert(0,str(ROOT/'scripts'))

def stage_dir(name):
    path=OUT/name;path.mkdir(parents=True,exist_ok=True);return path

def _json(value):
    if isinstance(value,dict):return {str(k):_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set)):return [_json(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    if hasattr(value,'item'):
        try:return _json(value.item())
        except (ValueError,TypeError):pass
    return str(value)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(_json(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def write_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')

def write_csv(path,df):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);df.to_csv(path,index=False,encoding='utf-8-sig')

def copy_artifact(source,dest):
    source=Path(source);source=source if source.is_absolute() else ROOT/source
    dest=Path(dest);dest=dest if dest.is_absolute() else OUT/dest
    row=dict(source=str(source),destination=str(dest),status='missing')
    if source.is_file():
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        row.update(status='available',bytes=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return row

def require(path,step):
    if not Path(path).is_file():raise FileNotFoundError(f'{path} missing; run step {step} first.')

def load_legacy():
    import run_m1_ordered
    return run_m1_ordered

def cached_audit_status():
    """Do cached, already-tested results belong to these exact inputs/code?"""
    folder=ROOT/'model_results/audit_fixed_data_oof'
    protocol=folder/'frozen_protocol.json';checks=folder/'audit_verification.json'
    status=dict(verified=False,input_matches=False,locked_files_checked=0,mismatches=[])
    if not protocol.is_file() or not checks.is_file():
        status['mismatches'].append('missing frozen protocol or verification');return status
    manifest=json.loads(protocol.read_text(encoding='utf-8'))
    verified=json.loads(checks.read_text(encoding='utf-8'))
    if not verified or not all(v is True for v in verified.values()):status['mismatches'].append('prior validation incomplete')
    locked=manifest.get('locked_sha256',{})
    for relative,expected in locked.items():
        path=ROOT/relative.replace('\\','/')
        good=path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected
        status['locked_files_checked']+=1
        if not good:status['mismatches'].append(relative)
        if relative.replace('\\','/')=='data/processed/target_items_daily_market.csv':status['input_matches']=good
    status['verified']=bool(locked) and status['input_matches'] and not status['mismatches']
    return status
