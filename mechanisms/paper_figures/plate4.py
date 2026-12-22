"""Alignment identity, empirical constituents and sample-size sensitivity."""
from vector import *
from visual_audit import gram, split, decompose

cols=[ink,'#445D89','#AB6504','#008676']
legend=[('普通对齐','Full alignment'),('公共项','Common'),('对角强度项','Radial'),('患者对项','Pairwise')]
keys=['full','common','radial','pair']

def demo(p):
    t=p.tr
    p.group('identity')
    p.title('a',26,39,'普通核对齐的正交分解','Orthogonal decomposition of kernel alignment',1040)
    p.label(1194,41,t('模拟示例','Simulation'),25,mute)
    p.legend(1373,20,316,div,['−0.400','0.000','0.400'],21)
    rng=np.random.default_rng([20261221,43])
    x=rng.normal(size=(10,4)); y=.85*x+.5*rng.normal(size=(10,4))
    k,l=[gram(z) for z in [x,y]]
    terms=decompose(k,l)
    for i,arr in enumerate([(k,*split(k)),(l,*split(l))]):
        y0=152+221*i
        p.label(101,y0+91,('K','L')[i],37,ink,True,italic=True)
        for j,(key,m) in enumerate(zip(keys,arr)):
            x0=305+406*j
            if i==0:
                p.label(x0,110,t(*legend[j]),28,cols[j],True)
            p.mat(x0-91,y0,182,m,div,-.4,.4,False,1.6)
            if j!=3:p.label(x0+203,y0+91,'+' if j else '=',42,mute)
            if i==0:
                p.dot(x0,354,3.6,mute)
            if i==1:
                p.label(x0,607,fmt(terms[key]),34,cols[j],True)
                if j!=3:p.label(x0+203,605,'+' if j else '=',37,ink)
    p.label(103,606,t('内积','Inner product'),23,mute,False,limit=159)
    p.line(26,651,1771,651,border)

def sample(folds,key,n):
    return [d['scores'][key] for f in folds for d in ([f] if n==76 else f['subsets'])]

def distribution(p,vals,x0,y0,w,h):
    # Each horizontal coordinate is an observed signed term. Vertical spread
    # has no quantitative meaning. No fits, tests or confidence intervals.
    x=lambda v:x0+w*((v+.06)/.81)
    p.line(x0,y0+h,x0+w,y0+h,border,1.7)
    for z in [0.,.35,.7]:
        a=x(z)
        p.line(a,y0+18,a,y0+h,'#BBCBD5' if z==0 else '#E0E6EB',1.4)
        p.label(a,y0+h+26,fmt(z),20,mute)
    vv=np.array([s['pair'] for s in vals[1]])
    assert min(vv)>-.06 and max(vv)<.75
    # Compact strip with deterministic vertical offsets; no horizontal jitter.
    rng=np.random.default_rng(20261221)
    for b in vv:
        yy=y0+h*.71+rng.uniform(-33,33)
        p.dot(x(b),yy,3.8,'#62AFAD')
    for i,v in enumerate(vals[0]):
        yy=y0+h*.27+(i-2)*11
        p.dot(x(v['pair']),yy,7.7,navy,white,1.6)
    for i,c in enumerate([navy,cols[3]]):
        a=x(mean(u['pair'] for u in vals[i])); b=y0+h*(.27 if i==0 else .71)
        p.label(x0+w+57,b,fmt(mean(u['pair'] for u in vals[i])),23,c,True)
        p.path([(a-10,b),(a,b-12),(a+10,b),(a,b+12)],c,white,2,True)

def fig(lang):
    p=Art('04_alignment_decomposition',1620,lang)
    t=p.tr
    folds=json.loads((ROOT.parent/'blca_e60.json').read_text())['folds']
    demo(p)
    p.group('contributions')
    p.title('b',26,702,'验证折与折内子样本的对齐构成','Full folds and within-fold subsamples',830)
    for i,(x,l) in enumerate(zip([933,1194,1480],legend[1:])):
        p.rect(x,690,24,24,cols[i+1],r=3)
        p.label(x+37,702,t(*l),25,ink,False,'start')
    p.label(30,764,t('柱顶为普通对齐，色带连接两种样本量下的同一分量。数值均为五折均值。','Bar tops show full alignment. Ribbons connect the same component across sample sizes. Values are five-fold means.'),24,mute,False,'start',1730)
    p.line(26,1266,1773,1266,border)
    p.group('pair_term_distributions')
    p.title('c',26,1318,'患者对项的分布','Distribution of the pairwise term',706)
    p.dot(820,1319,8,navy)
    p.label(845,1318,t('完整验证折  5 个','5 full folds'),23,ink,False,'start',260)
    p.dot(1124,1319,7,'#62AFAD')
    p.label(1148,1318,t('子样本  5 × 64 次','5 × 64 subsets'),23,ink,False,'start',315)
    p.path([(1528,1318),(1538,1306),(1548,1318),(1538,1330)],cols[3],None,2,True)
    p.label(1562,1318,t('均值','Mean'),23,ink,False,'start')
    base=1184; height=292
    for v in [.0,.5,1.]:
        y=base-height*v
        p.label(83,y,fmt(v),21,mute,False,'end')
        p.line(97,y,1760 if v<1 else 119,y,'#DAE2EA',1.6)
    for j,b in enumerate('WRFS'):
        cx=300+416*j
        p.group('composition_'+b)
        vals=[sample(folds,b,n) for n in [76,32]]
        for group in vals:
            for d in group:
                assert abs(sum(d[k] for k in keys[1:])-d['full'])<1e-9
        q=np.array([[mean(u[k] for u in g) for k in keys] for g in vals])
        assert np.all(q>0) and np.all(q<1)
        p.label(cx,821,b,31,colors[b],True)
        bounds=base-height*np.cumsum(np.column_stack([np.zeros(2),q[:,1:]]),1)
        for i,c in enumerate(cols[1:]):
            x1,x2=cx-53,cx+53
            a,u=bounds[:,i]
            d,v=bounds[:,i+1]
            p.path([(x1,a),(cx,a,cx,u,x2,u),(x2,v),(cx,v,cx,d,x1,d)],color([white,c],.27),None,1,True)
        for i,n in enumerate([76,32]):
            x=cx+(-103 if i==0 else 103)
            for r,c in enumerate(cols[1:]):
                y=bounds[i,r+1];dy=height*q[i,r+1]
                p.rect(x-50,y,100,dy,c)
                if dy>30:p.label(x,y+.5*dy,fmt(q[i,r+1]),22,white,True)
            p.label(x,bounds[i,-1]-28,fmt(q[i,0]),26,ink,True)
            p.label(x,1222,'n = '+str(n),23,mute)
        if j<3:p.line(cx+208,798,cx+208,1240,border,1.3)
        p.group('pairwise_'+b)
        p.label(cx,1374,b,29,colors[b],True)
        distribution(p,vals,cx-177,1382,278,179)
    for y0,n in [(1430,76),(1509,32)]:
        p.label(56,y0,str(n),22,navy if n==76 else cols[3],True)
    p.finish()

if __name__=='__main__':
    for lang in ['zh','en']:fig(lang)

