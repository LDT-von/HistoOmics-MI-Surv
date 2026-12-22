"""Print sanitized dispatch state. Exit status is separate from a verified completion."""
from pathlib import Path
import json,subprocess,re,sys,collections
root=Path('/data1/decur_runs')
d=root/'dispatch_u2w5_native5f01'
out=root/'UNI2H_W5_native_10C5F_B32_P4096_E60_Every1_01'
def tail(p):
    if p.is_file():
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-28000))
            return f.read().decode(errors='replace')
    return ''
def info(t):
    for line in t.splitlines()[-22:]:
        if re.search('TCGA-|patient_id|rna_npy|.npy',line,re.I):continue
        if re.match(r'\s+File .*py", line \d+',line) or re.match(r'^[\w.]*Error:|^Traceback|^SYNTHETIC_OK|^.*: OK$|^.*Killed ',line):
            print(line[:205])
print('dispatch',d.is_dir(),'output',out.is_dir(),'exit',(d/'exit.code').read_text().strip() if (d/'exit.code').is_file() else 'pending')
print('gpu',subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free','--format=csv,noheader'],text=True).strip())
print('session',subprocess.run(['tmux','has-session','-t','='+d.name],stderr=subprocess.DEVNULL).returncode==0)
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid!=__import__('os').getuid():continue
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if (out.name+'.pyz').encode() not in args or b'--run' not in args:continue
        if (proc/'cwd').resolve()!=d:continue
        io={k:int(v)//1048576 for k,v in (line.split(': ') for line in (proc/'io').read_text().splitlines()) if k in ('read_bytes','rchar','wchar')}
        print('training_io_MiB',io)
    except OSError:pass
if d.is_dir():
    info(tail(d/'dispatch.log'))
    info(tail(d/'synthetic.log'))
    s=tail(d/'train.log')
    info(s)
    last={}
    for line in s.splitlines():
        try:
            event=json.loads(line)
            stage=event.get('stage','')
        except Exception:continue
        if stage in ['ssl','exploratory_val','begin_fold','verified_rosters','fold_ok','complete','disposable_step','checking_slides','preflight_ok','waiting_for_gpu','cancer_ok']:
            if stage in ('begin_fold','checking_slides'):last={}
            last[stage]={k:event[k] for k in ['cancer','fold','epoch','steps','seconds','draws','peak_GiB','elapsed','folds','points','slides','patients'] if k in event}
    print('latest',last)
    if out.is_dir():
        print('done',len(list(out.glob('*/fold*/report.json'))),'pending',[p.parent.name+'/'+p.name for p in out.glob('*/pending*')])
        if any(out.glob('*/pending*')):
            for folder in out.glob('*/pending*'):
                h=folder/'history.jsonl'
                if h.is_file():
                    ls=[]
                    for line in h.read_text().splitlines():
                        try:ls.append(json.loads(line))
                        except ValueError:pass
                    b=[r for r in ls if r['stage']=='ssl']
                    if b:print('ssl_epochs',len(b),'last_seconds',round(b[-1]['seconds'],1),'avg_seconds',round(sum(x['seconds'] for x in b)/len(b),1))
                    print('val_epochs',sum(r['stage']=='exploratory_val' for r in ls))
