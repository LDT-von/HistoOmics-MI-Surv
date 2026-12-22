"""Offline audit of the manuscript artwork and the exact data used for rendering."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json
import xml.etree.ElementTree as ET
from statistics import mean
import numpy as np
from pypdf import PdfReader
from PIL import Image
from legends import plates,ROOT as D,OUT as O
from vector import fmt,pct

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text(encoding='utf8'))
def close(a,b,eps=1e-9):
    assert abs(a-b)<eps,(a,b)
def val(f,k):return f[k]['cls'] if k in {'F','S'} else f[k]
def audit():
    assert __debug__,'Enable Python assertions'
    ref=load(D.parent/'MANIFEST.json')
    assert sha(D/'plot_data.json')=='82b5497158caf619b7fe9a97692e05d1d405463378b46b7cf01ccba356e503e3'
    assert sha(D/'visual_audit.py')=='b8eb92d3eca3fcfc22497952630ad4a1d6d83f5905b5cb012a16b3cd45c310e3'
    for n in ['blca_e60.json','blca_crossed.json','synthetic_raw.json']:
        assert sha(D.parent/n)==ref['files'][n]
    g=load(D/'plot_data.json')
    x=load(D.parent/'blca_e60.json')
    y=load(D.parent/'blca_crossed.json')
    s=load(D.parent/'synthetic_raw.json')
    assert g['package']==y['package']==x['sha']==ref['training_archive_sha256']
    assert g['epoch']==x['epoch']==y['epoch']==60 and g['precision']=='float32'
    assert x['permutations']==2047 and g['checks']['maps']=='ok'
    assert len(g['folds'])==5 and len(s['synthetic']['simulations'])==256
    for i,(f,r,q) in enumerate(zip(g['folds'],x['folds'],y['folds'],strict=True)):
        for key in ('hashes','manifest','fold'):
            assert f[key]==r[key]==q[key]
        assert f['fold']==i and f['grid']==76**2 and r['n']==76 and len(r['subsets'])==64
        assert f['fp32_max_error']<1e-5 and r['risk_error']==0
        for br in 'WRFS':
            a=f['figures']['relations'][br]
            for metric in ('full','u'): close(a[metric],r['scores'][br][metric],1e-8)
            for name in ('target','cls','shuffle'):
                m=np.array(a[name])
                assert m.shape==(19,19) and np.isfinite(m).all()
                assert np.allclose(m,m.T,atol=1e-10) and not np.any(m.diagonal())
            for hist in ('hist','sh_hist'):
                m=np.array(a[hist])
                assert m.shape==(60,60) and m.sum()==2850 and m.min()>=0
            for v in [r,*r['subsets']]:
                a=v['scores'][br]
                close(sum(a[u] for u in ['common','radial','pair']),a['full'])
        for br in ['F','S','logits','risk']:
            k='head' if br=='logits' else br
            m=np.array(f['figures']['grid'][k])
            assert m.shape==(19,19) and m.min()>=0
            if i==0:assert m.max()<=.50
            a=val(f,br)
            close(m.mean(),val(q,br)['wr'])
            close(sum(a[key] for key in ['w','r','wr']),1.)
            close(a['wr'],a['wr_variance']/a['variance'])
            for metric in ['w','r','wr']:close(a[metric],val(q,br)[metric])
        assert val(f,'S')['wr']>val(f,'F')['wr']
    print('Five folds agree with archived hashes, 14,250 pairs per branch and condition, 28,880 combinations.')
    labels=[['U = '+fmt(mean(r['scores'][b]['u'] for r in x['folds'])) for b in 'WRFS'],
            [pct(mean(val(f,k)['wr'] for f in g['folds'])) for k in ['F','S','logits','risk']],
            [fmt(mean(a[m] for a in s['synthetic']['simulations'] if a['case']==tag))
              for m in ['u','full'] for tag in ['independent','shared']],
            [fmt(mean(v['scores']['S'][m] for f in x['folds'] for v in ((f,) if n==76 else f['subsets'])))
              for m in ['full','pair'] for n in (76,32)]]
    assert fmt(.5435)=='0.544' and fmt(-.0001)=='0.000'
    for lang in ('zh','en'):
        joined=PdfReader(O/('BLCA_W5_figures_'+lang+'.pdf'))
        assert len(joined.pages)==4
        for i,(base,*_) in enumerate(plates):
            stem=base+'_'+lang
            pdf=PdfReader(O/'pdf'/(stem+'.pdf'))
            assert len(pdf.pages)==1
            page=pdf.pages[0]
            assert abs(float(page.mediabox.width)*25.4/72-180)<.001
            assert page.get_contents().get_data()==joined.pages[i].get_contents().get_data()
            body=page.extract_text()
            assert '\ufffd' not in body and len(body)>160
            tree=ET.parse(O/'svg'/(stem+'.svg')).getroot()
            assert tree.get('width')=='180mm' and len(tree.findall('{*}g'))>2
            svgtext='\n'.join(t.text for t in tree.iter('{http://www.w3.org/2000/svg}text'))
            for label in labels[i]:
                assert label in body and label in svgtext,(stem,label)
            with Image.open(O/'png'/(stem+'.png')) as im:
                assert im.width==4252 and abs(im.info['dpi'][0]-600)<.1
                im.verify()
    with ZipFile(O/'论文机制图与图注.docx') as z:
        assert z.testzip() is None
        assert len([n for n in z.namelist() if n.startswith('word/media/')])==4
        for i,(b,num,title,*_) in enumerate(plates):
            assert z.read('word/media/image%d.png'%(i+1))==(O/'png'/(b+'_zh.png')).read_bytes()
            assert title in z.read('word/document.xml').decode()
    print('Eight vector PDFs + SVGs + 600 dpi PNGs, both multi-page PDFs and four original Word images OK.')
if __name__=='__main__':audit()

