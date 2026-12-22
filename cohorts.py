"""Only DSS train/val. Crosswalk by the patient key and ALL original slide basenames."""
from pathlib import Path
import csv,json,hashlib,sys,collections,re,math
Q=Path('/data1/decur_runs')
ARCHIVE=Q/'dispatch_v1late_01/V1_DSS_7C5F_B16_E60_Val31to60.pyz'
PARENT='3cd4e4f91b9b0fbed3e53304d73939fc06339c9fc2529080eb8fc9ec933fc3e2'
CANCERS='skcm hnsc lusc luad coadread stad kirc ucec blca brca'.split()
EXPECTED=dict(zip(CANCERS,[388,436,454,448,553,349,488,487,380,773]))
def ck(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(rows):
    result={}
    for r in rows:
        pid=r['patient_id'].strip()
        ck(pid not in result and re.fullmatch('TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}',pid) and r['split'] in ('train','val'),'duplicate, split or identity')
        ck(math.isfinite(float(r['time'])) and float(r['time'])>=0 and float(r['event']) in (0,1),'bad label')
        result[pid]=r
    return result
def slides(r):
    w=r['wsi_pt'].strip()
    vals=json.loads(w) if w.startswith('[') else [w]
    ck(vals and all(Path(n).name.upper().startswith(r['patient_id']+'-') and Path(n).suffix=='.pt' for n in vals),'slide mapping')
    return vals
def table(p,q):
    a,b=index(read(p)),index(read(q))
    ck(a.keys()==b.keys(),'label roster')
    for pid,r in a.items():
        y=b[pid]
        ck(y['split']==r['split'] and float(y['event'])==float(r['event']) and math.isclose(float(y['time']),float(r['time']),rel_tol=2e-7,abs_tol=2e-6),'label mismatch')
    return a,b
def get(base,mode,only=None):
    ck(mode in ('common','native'),'unknown split')
    cs=only or CANCERS
    jobs=base.jobs(base.QUEUE,'uni',cs)
    paths=base.identify_inputs([base.QUEUE,Q/'MULTICANCER_5FOLD_INPUTS'],[jobs[c][k] for c in cs for k in range(5)])
    for c in cs:
        b=Q/'UNI2H_FEATURES'/c/'pt_files'
        a=Path('/data1/TCGA-UNI2-h-features')/c/'uni2-h'/'pt_files'
        conv={Path(z['output_pt']).stem for z in read(b.parent/'manifest.csv') if z['status']=='converted' and
              Path(z['output_pt']).parent==b and Path(z['input_h5']).parent==a and Path(z['input_h5']).stem==Path(z['output_pt']).stem}
        allfolds=[]
        rosters=[]
        for k in range(5):
            job=jobs[c][k][1]
            h=job['input_sha256']
            p=paths[h['manifest']]
            u=Q/'UNI2H_5FOLD_INPUTS'/(c+'_fold'+str(k))
            m=json.loads((u/'metadata.json').read_text())
            q=u/'manifest.csv'
            ref=u/'survival_reference.csv'
            ck(job['endpoint']=='DSS' and str(m['endpoint']).startswith('DSS') and Path(m['feature_source'])==b,'endpoint or source')
            ck(digest(q)==m['manifest_sha256'] and digest(ref)==m['survival_reference_sha256'],'source hash changed')
            ck(digest(p.parent/'genes.txt')==digest(u/'genes.txt')==m['gene_order_sha256'],'genes mismatch')
            orig,ol=table(p,paths[h['survival_reference']])
            new,nl=table(q,ref)
            shared=orig.keys()&new.keys()
            ck(len(shared)==EXPECTED[c],'cohort drift')
            for pid in shared:
                ck(all(float(ol[pid][x])==float(nl[pid][x]) for x in ('time','event')),'DSS source disagreement')
                ck(sorted(Path(x).stem for x in slides(orig[pid]))==sorted(Path(x).stem for x in slides(new[pid])),'slide set changed')
            kept=shared if mode=='common' else set(new)
            source,labels,root=(orig,ol,p.parent) if mode=='common' else (new,nl,q.parent)
            rows=[];refs=[];roster={};seen=set()
            for pid,r in source.items():
                if pid not in kept:continue
                ss=[]
                for name in slides(r):
                    stem=Path(name).stem
                    pt=b/(stem+'.pt')
                    ck(stem not in seen and stem in conv and pt.is_file() and pt.resolve().parent==b and (a/(stem+'.h5')).is_file(),'missing or duplicate slide')
                    seen.add(stem)
                    ss.append(str(pt))
                y=(root/r['rna_npy']).resolve()
                ck(y.is_file(),'missing RNA')
                rr=labels[pid]
                rows.append(dict(patient_id=pid,split=r['split'],time=r['time'],event=r['event'],rna_npy=str(y),wsi_pt=json.dumps(ss)))
                refs.append(dict(patient_id=pid,split=r['split'],time=rr['time'],event=rr['event']))
                roster[pid]=(float(rr['time']),float(rr['event']),tuple(sorted(ss)))
            rosters.append(roster)
            tr,va=[[r for r in rows if r['split']==s] for s in ('train','val')]
            counts=[len(tr),len(va),sum(int(float(r['event'])) for r in tr),sum(int(float(r['event'])) for r in va)]
            ck(counts[2]>=12 and counts[3]>0,'insufficient events')
            allfolds.append((rows,refs,counts))
        ck(all(rosters[0]==r for r in rosters),'identity, slides or outcomes differ between folds')
        cv=collections.Counter(z['patient_id'] for rr,_,_ in allfolds for z in rr if z['split']=='val')
        ck(set(cv)==set(rosters[0]) and set(cv.values())=={1},'incomplete five-fold validation coverage')
        yield c,allfolds
if __name__=='__main__':
    try:
        ck(digest(ARCHIVE)==PARENT,'wrong package')
        sys.path.insert(0,str(ARCHIVE))
        from scripts import shared4096 as s
        for c,ff in get(s.base,sys.argv[1]):
            print('OK',c,*(str(row[2][0])+'/'+str(row[2][1])+'/'+str(row[2][3]) for row in ff),flush=True)
    except Exception as e:
        import traceback
        print(type(e).__name__,[(x.name,x.lineno) for x in traceback.extract_tb(e.__traceback__)][-4:])
        raise SystemExit(1)
