"""Build isolated W5 or W0 zipapps using pinned V1 and W5 source modules."""
import io,sys,hashlib,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent
def load(file,digest):
    b=(P.parent/file).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    z=zipfile.ZipFile(io.BytesIO(b))
    return {n:z.read(n).decode() for n in z.namelist()}
def build(arm,split,version):
    assert arm in ('W5','W0','MIIB','MIIB_G','MIIB_O')
    assert split in ('common','native') and version.isdigit()
    w0=arm=='W0'
    factors={'W5':(1.5,.125),'W0':(1.,.25),'MIIB':(0.,0.),'MIIB_G':(1.5,0.),'MIIB_O':(0.,.125)}
    geom,off=factors[arm]
    weights=[1,1,1,.01 if w0 else .02,.01 if w0 else .005,geom,off]
    name=f'UNI2H_{arm}_{split}_10C5F_B32_P4096_E60_Every1_{version}'
    src=load('v1-multicancer/V1_DSS_7C5F_B16_E60_Val31to60.pyz','3cd4e4f91b9b0fbed3e53304d73939fc06339c9fc2529080eb8fc9ec933fc3e2')
    w=load('v1-v1-gradient-audit/paired_e60/release_01/PairedDSS60_F0_lusc_W5_01.pyz','dfde27a7dec0fa236f182494441c6e6860b6fbb49f177f8b5c05616d97d10f10')
    assert {k for k in src if src[k]!=w[k]}=={'scripts/shared4096.py','scripts/v1late.py','comparison_miib.py'}
    if not w0:src['comparison_miib.py']=w['comparison_miib.py']
    src.pop('scripts/v1late.py')
    shared='scripts/shared4096.py'
    s=src[shared]
    def splice(a,b,text):
        nonlocal s
        i=s.index(a)
        s=s[:i]+text+s[s.index(b,i):]
    s=s[:s.index('def run_fold(')]+s[s.index('FILES = ('):s.index('def summary(')]
    if 'def run_pending(' in s:s=s[:s.index('def run_pending(')]
    wb=w[shared]
    splice('    def batch(self, model, ix, *, epoch=None):','def initialize(',wb[wb.index('    def batch(self, model, ix, *, epoch=None):'):wb.index('def initialize(')])
    splice('def batch_sizes','def indices','''def batch_sizes(count):
    groups,tail=divmod(count,BATCH)
    require(groups>0,"not enough patients")
    # U-centering needs at least four. Only for tails 1..3, borrow the minimum from the preceding group.
    if 0<tail<4:return (BATCH,)*(groups-1)+(BATCH+tail-4,4)
    return (BATCH,)*groups+((tail,) if tail else ())

''')
    splice('        self.primary = [','        self.draws = 0','''        self.primary=[]
        # Bound VRAM for 1536-wide features. Never discard or re-quantize an input.
        budget=5*GIB
        for i,src in enumerate(sources):
            n=min(PATCHES,src.n_patches)*src.feature_dim*4
            dest=device if budget>=n else torch.device("cpu")
            self.primary.append(base.RealBag(read_rows(src,indices(src.n_patches,i,None),dest)))
            if dest==device:budget-=n
        self.cache={}
''')
    for x,y in [
        ('Seven independent UNI DSS five-fold experiment.', 'UNI2-h five-fold DSS.'),
        ('13, 4096, 16, 4, 60','13, 4096, 32, 4, 60'),('START, INTERVAL = 31, 1','START, INTERVAL = 1, 1'),
        ('V1_DSS_7C5F_B16_E60_Val31to60',name),
        ('CANCERS = "coadread hnsc kirc luad lusc skcm ucec".split()','from cohorts import CANCERS'),
        ('encoder="uni"','encoder="uni2-h", width=1536, split_source='+repr(split)+', arm='+repr(arm)),
        ('balanced_15_16_17_blca_original','full32_keep_tail_min4'),
        ('offdiag=.25,','offdiag='+repr(off)+', weights='+repr(weights)+','),
        ('return x.unsqueeze(0)','return x.to(self.device).unsqueeze(0)'),
        ('                if c > best_c:','''                if epoch == limit:
                    import shutil
                    for fn in ("four.npz","four_cv.json","validation.csv"):
                        shutil.copyfile(work/fn,folder/("e60_"+fn))
                    shutil.copyfile(path,folder/"encoder_e60.pt")
                if c > best_c:'''),
        ('FILES = ("curve.csv",','FILES = ("encoder_e60.pt","e60_four.npz","e60_four_cv.json","e60_validation.csv","curve.csv",'),
        ('for point in curve:\n        (folder/f"snapshot_{point[\'epoch\']}.pt").unlink()','# snapshots retained until the report has passed validation'),
        ('    row = obj["result"]','''    history=[json.loads(line) for line in (dest/"history.jsonl").read_text().splitlines()]
    for stage in ("ssl","exploratory_val"):
        require([x["epoch"] for x in history if x.get("stage")==stage]==list(range(1,LIMIT+1)), "missing epochs")
    row = obj["result"]'''),
        ('    best = peak_row(curve)','''    vals=[x for x in history if x.get("stage")=="exploratory_val"]
    require(all(u["scores"][k]==v["scores"][k] for u,v in zip(curve,vals,strict=True) for k in ("c","nll")), "curve drift")
    best = peak_row(curve)''')]:
        assert s.count(x)==1,x
        s=s.replace(x,y)
    src[shared]=s
    src['__main__.py']='from u2 import main\nmain()\n'
    for file in ('cohorts.py','u2.py'):
        src[file]=(P/file).read_text(encoding='utf8')
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        for k,t in sorted(src.items()):
            compile(t,k,'exec')
            z.writestr(zipfile.ZipInfo(k),t.encode(),compress_type=zipfile.ZIP_DEFLATED)
    b=out.getvalue()
    path=P/(name+'.pyz')
    if path.exists():assert path.read_bytes()==b,'use a new version'
    else:
        with path.open('xb') as f:f.write(b)
    print(path.name,hashlib.sha256(b).hexdigest())
if __name__=='__main__':build(*sys.argv[1:])
