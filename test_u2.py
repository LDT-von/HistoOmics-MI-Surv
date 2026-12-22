"""Offline check. Never initializes CUDA. Train, freeze and verify on a small synthetic cohort."""
import sys,tempfile,hashlib,json
from pathlib import Path
pack=Path(sys.argv[1]).resolve()
assert pack.suffix=='.pyz'
sys.path.insert(0,str(pack))
import u2 as u
from u2 import torch,np,s,base
assert str(Path(s.__file__)).startswith(str(pack))
assert s.CONFIG['weights']==dict(W5=[1,1,1,.02,.005,1.5,.125],W0=[1,1,1,.01,.01,1,.25],MIIB=[1,1,1,.02,.005,0,0],MIIB_G=[1,1,1,.02,.005,1.5,0],MIIB_O=[1,1,1,.02,.005,0,.125])[s.CONFIG['arm']]
assert s.CONFIG['width']==1536 and s.CONFIG['encoder']=='uni2-h' and not s.CONFIG['test_evaluated']
assert s.SEED==13 and s.LIMIT==60 and s.START==s.INTERVAL==1 and s.PATCHES==4096
assert s.v.miib.MIIB_SETTINGS['view_noise']==.20
for n in range(230,900):
    parts=s.batch_sizes(n)
    assert sum(parts)==n and min(parts)>=4 and max(parts)==32
torch.set_num_threads(1)
torch.manual_seed(81)
device=torch.device('cpu')
def test(folder):
    # exercise all original tensor and survival loaders, no real data
    rows=[]
    refs=[]
    for i in range(56):
        ident='dummy'+str(i)
        split='train' if i<40 else 'val'
        y=folder/f'{i}.npy'
        np.save(y,torch.randn(47).numpy())
        pt=folder/f'{i}.pt'
        torch.save(torch.randn(9+i%3,16),pt)
        refs.append(dict(patient_id=ident,split=split,time=i+1,event=int(i%3!=0)))
        rows.append(dict(**refs[-1],wsi_pt=json.dumps([str(pt)]),rna_npy=str(y)))
    u.put(folder/'manifest.csv',rows)
    u.put(folder/'ref.csv',refs)
    original=base.load_stream_manifest(folder/'manifest.csv','single_view',include_test=False)
    try:
        byid={i:b for part in original.values() for i,b in zip(part['ids'],part['bags'],strict=True)}
        d=u.fold_data(rows,byid)
        fp=base.stream_cohort_fingerprint(d,'single_view')
        assert fp==base.stream_cohort_fingerprint(original,'single_view')
        ref=base.read_reference(folder/'ref.csv',d)
        ct=[40,16,int(ref['train'][1].sum()),int(ref['val'][1].sum())]
        e,scaler,y=u.select(d,ref,ct,device)
        cache=s.SharedTraining(d['train']['bags'],y,device)
        assert cache.sizes==(32,8)
        s.LIMIT=2
        ssl=s.train(cache,folder,limit=2)
        best,end=s.score_snapshots(cache.primary,y,d['val'],scaler,ref,e,folder,device,limit=2)
        hist=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        for row in hist[:2]:u.verify_loss(row)
        assert len(hist)==4 and ssl['draws']==80 and end['epoch']==2
        assert (folder/'encoder_e60.pt').exists() and (folder/'encoder_selected.pt').exists()
        assert (folder/'snapshot_1.pt').exists()
        for epoch,row in enumerate(hist[2:],1):
            assert row['epoch']==epoch and row['scores']['pairs']==len(s.n.r.pairs(*ref['val'])[0])
    finally:base.close(original)
with tempfile.TemporaryDirectory() as f:
    test(Path(f))
print('SYNTHETIC_OK',pack.name,hashlib.sha256(pack.read_bytes()).hexdigest())
