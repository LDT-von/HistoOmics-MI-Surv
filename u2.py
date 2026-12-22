"""Single GPU fold queue. All individual records stay inside the private experiment directory."""
from pathlib import Path
import os,sys,shutil,subprocess,json,hashlib,gc,time,csv,math
from cohorts import get,ck,digest,Q,CANCERS
from scripts import shared4096 as s
import torch,numpy as np
from threadpoolctl import threadpool_limits
base=s.base
def log(tag,**kw):
    print(json.dumps(dict(stage=tag,**kw),allow_nan=False),flush=True)
def freeze(f,obj):
    if f.exists():ck(json.loads(f.read_text())==obj,'config drift')
    else:base.publish(f,obj)
def put(f,rows):
    import io
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    data=buf.getvalue().encode()
    if f.exists():ck(f.read_bytes()==data,'crosswalk changed')
    else:
        with f.open('xb') as h:h.write(data)
def verify_loss(h):
    w=s.CONFIG['weights']
    actual=(w[0]*h['diversity']-w[1]*h['alignment']-w[2]*h['synergy_alignment']
            -w[3]*h['entropy']-w[4]*h['synergy_entropy'])
    ck(math.isclose(h['miib'],actual,abs_tol=3e-6,rel_tol=1e-5),'wrong MIIB weights')
    ck(math.isclose(h['geometry'],w[5]*h['original_geometry']+w[6]*h['offdiag'],abs_tol=2e-6,rel_tol=1e-5),'wrong geometry weights')
def check(dest,key):
    row=s.check_report(dest,key)
    history=[json.loads(l) for l in (dest/'history.jsonl').read_text().splitlines()]
    for h in history:
        if h['stage']=='ssl':
            verify_loss(h)
            ck(h['mean_grad_norm']>0 and h['batch_sizes']==row['ssl']['batch_sizes'] and h['draws']==h['epoch']*row['train'],'SSL accounting')
        if h['stage']=='exploratory_val':
            metrics=h['scores']
            ck(0<=metrics['c']<=1 and math.isfinite(metrics['nll']) and metrics['pairs']==row['pairs'],'validation accounting')
    ck(row['ssl']['selected_epoch']>=1 and row['final']['epoch']==s.LIMIT,'epoch selection')
    return row
def select(d,ref,tally,device):
    tr,va=d['train'],d['val']
    ck(set(tr['ids']).isdisjoint(va['ids']),'leakage')
    ck([len(tr['ids']),len(va['ids']),int(ref['train'][1].sum()),int(ref['val'][1].sum())]==tally,'count changed')
    times,events=ref['train']
    edges=base.checked_edges.__globals__['dct_bin_edges'](times,events,4)
    scaler=base.fit_rna_scaler(tr['rna'],'clamp')
    for k in ('train','val'):
        y=base.transform_rna(d[k]['rna'],scaler)
        ck(torch.isfinite(y).all().item(),'nonfinite omics')
        s.n.r.pairs(*ref[k])
        base.discretize_labels(ref[k][0],edges)
    for i,j in s.n.m.StratifiedKFold(4,shuffle=True,random_state=s.SEED).split(times,events):
        for idx in (i,j):s.n.r.pairs(times[idx],events[idx])
    return edges,scaler,base.transform_rna(tr['rna'],scaler)
def verify_input(d):
    # Complete tensor finiteness and exact duplicates, plus origin stamps.
    unique=set()
    bags=set()
    for part in ('train','val'):
        for bag in d[part]['bags']:
            ck(bag.n_patches>0 and bag.feature_dim==1536,'width/rows')
            for path in bag.paths:
                x=bag._mapped[path]
                ck(x.dtype==torch.float32 and x.is_contiguous(),'unexpected storage')
                h=hashlib.sha256(str(x.shape).encode())
                for block in x.split(4096):
                    ck(bool(torch.isfinite(block).all()),'nonfinite slide')
                    h.update(memoryview(block.numpy()).cast('B'))
                ck(h.digest() not in unique,'repeated WSI')
                unique.add(h.digest())
            a=s.read_rows(bag,s.indices(bag.n_patches,0,None),torch.device('cpu'))
            ck(bool(a.any()),'zero pathology')
            b=hashlib.sha256(memoryview(a.numpy()).cast('B')).digest()
            ck(b not in bags,'repeated eval pathology')
            bags.add(b)
            bag.assert_unchanged()
    return len(unique)
def fold_data(rows,byid):
    # Reuse only immutable slide mappings, not fitted transforms or role assignments.
    out={}
    for part in ('train','val'):
        rr=[r for r in rows if r['split']==part]
        ids=[r['patient_id'] for r in rr]
        bags=[byid[k] for k in ids]
        rna=[]
        for bag,r in zip(bags,rr,strict=True):
            ck(tuple(json.loads(r['wsi_pt']))==tuple(bag.paths),'order mismatch')
            y=np.load(r['rna_npy'],allow_pickle=False)
            ck(y.ndim==1 and np.issubdtype(y.dtype,np.number) and not np.iscomplexobj(y) and np.isfinite(y).all(),'RNA format')
            rna.append(torch.from_numpy(y.astype(np.float32)))
        out[part]=dict(ids=ids,bags=bags,rna=torch.stack(rna),
             time=torch.tensor([float(r['time']) for r in rr],dtype=torch.float32),
             event=torch.tensor([float(r['event']) for r in rr],dtype=torch.float32))
    return out
def idle():
    while True:
        proc=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        other=[pid for pid in proc.split() if pid!=str(os.getpid())]
        if not other:return
        log('waiting_for_gpu')
        time.sleep(180)
def clean():
    gc.collect()
    if torch.cuda.is_initialized():torch.cuda.empty_cache()
def fit(task,d,ref,folder,key,device):
    c,k,tally=task
    start=time.monotonic()
    edges,scaler,rna=select(d,ref,tally,device)
    tr,va=d['train'],d['val']
    idle()
    clean()
    ck(torch.cuda.mem_get_info(device)[0]>25*s.GIB and shutil.disk_usage(folder).free>35*s.GIB,'free resources')
    torch.save(scaler,folder/'rna_scaler.pt')
    cache=s.SharedTraining(tr['bags'],rna,device)
    ssl=s.train(cache,folder)
    primary=cache.primary
    del cache
    clean()
    base.publish(folder/'ssl_done.json',ssl)
    primary=[base.RealBag(x.x.to(device)) for x in primary]
    peak,final=s.score_snapshots(primary,rna,va,scaler,ref,edges,folder,device)
    ssl['selected_epoch']=peak['epoch']
    res=dict(cancer=c,fold=k,train=tally[0],val=tally[1],train_events=tally[2],events=tally[3],
             pairs=len(s.n.r.pairs(*ref['val'])[0]),rna_dim=rna.shape[1],ssl=ssl,
             scores=peak['scores'],factor=peak['factor'],alpha=peak['alpha'],final=final,
             seconds=time.monotonic()-start)
    ck(base.stream_cohort_fingerprint(d,'single_view')==key['data'],'input drift')
    files={f:digest(folder/f) for f in s.FILES}
    base.publish(folder/'report.json',dict(key=key,files=files,result=res))
    return check(folder,key)
def run_cancer(c,ff,app,device):
    root=s.ROOT/c
    root.mkdir(exist_ok=True)
    files=[]
    for k,(rows,refs,counts) in enumerate(ff):
        inputs=root/'inputs'/f'fold{k}'
        inputs.mkdir(parents=True,exist_ok=True)
        manifest,reference=inputs/'manifest.csv',inputs/'survival_reference.csv'
        put(manifest,rows)
        put(reference,refs)
        files.append((manifest,reference))
    log('checking_slides',cancer=c)
    cohort=base.load_stream_manifest(files[0][0],'single_view',include_test=False)
    try:
        slides=verify_input(cohort)
        byid={i:b for part in cohort.values() for i,b in zip(part['ids'],part['bags'],strict=True)}
        planned=[]
        for k,(rows,refs,counts) in enumerate(ff):
            d=fold_data(rows,byid)
            ref=base.read_reference(files[k][1],d)
            finger=base.stream_cohort_fingerprint(d,'single_view')
            if k==0:ck(finger==base.stream_cohort_fingerprint(cohort,'single_view'),'loader disagreement')
            select(d,ref,counts,device)
            key=dict(bundle=app,config=s.CONFIG,cancer=c,fold=k,data=finger,
                     input_files=[digest(x) for x in files[k]],torch=str(torch.__version__))
            planned.append(key)
        freeze(root/'inputs'/'checked.json',planned)
        log('preflight_ok',cancer=c,folds=5,patients=len(byid),slides=slides)
        results=[]
        for k,(rows,refs,counts) in enumerate(ff):
            key=planned[k]
            dest=root/f'fold{k}'
            if not dest.exists():
                work=root/f'pending{k}'
                work.mkdir()
                d=fold_data(rows,byid)
                ref=base.read_reference(files[k][1],d)
                ck(base.stream_cohort_fingerprint(d,'single_view')==key['data'],'input changed')
                log('begin_fold',cancer=c,fold=k,counts=counts)
                result=fit((c,k,counts),d,ref,work,key,device)
                ck(key['input_files']==[digest(x) for x in files[k]],'manifest changed')
                work.rename(dest)
                # Release only this newly completed fold's disposable SSL snapshots.
                # Both the selected and the final checkpoint have been separately verified.
                for epoch in range(1,s.LIMIT+1):
                    (dest/f'snapshot_{epoch}.pt').unlink()
                clean()
            result=check(dest,key)
            results.append(result)
            log('fold_ok',cancer=c,fold=k,elapsed=result['seconds'])
        freeze(root/'summary.json',results)
        log('cancer_ok',cancer=c)
    finally:base.close(cohort)
def main():
    import fcntl
    os.umask(0o077)
    ck(sys.argv[1:]==['--run'] and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','usage')
    app=Path(sys.argv[0]).resolve()
    ck(app.name==s.NAME+'.pyz' and s.ROOT==Q/s.NAME and s.BATCH==32 and s.PATCHES==4096 and s.LIMIT==60 and s.START==1,'package mismatch')
    sha=digest(app)
    folds=list(get(base,s.CONFIG['split_source']))
    ck([c for c,_ in folds]==CANCERS,'incomplete schedule')
    s.ROOT.mkdir(exist_ok=True)
    freeze(s.ROOT/'plan.json',dict(bundle=sha,config=s.CONFIG,counts={c:[t[2] for t in ff] for c,ff in folds}))
    log('verified_rosters',folds=50)
    with (Q/'.blca234.lock').open('a') as fh,threadpool_limits(1,user_api='blas'):
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle()
        device=torch.device('cuda:0')
        ck(torch.cuda.is_available() and '5090' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),'GPU')
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        for c,ff in folds:
            run_cancer(c,ff,sha,device)
            clean()
        log('complete',folds=50,points=3000)
