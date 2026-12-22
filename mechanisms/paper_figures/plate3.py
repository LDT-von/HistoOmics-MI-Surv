from vector import *
def unit(a):return a/np.linalg.norm(a)
def gram(x):
    a=x-x.mean(0)
    return unit(a@a.T)
def u(a):
    n=len(a); z=a.copy()
    np.fill_diagonal(z,0.)
    s=z.sum(1)
    z-=(s[:,None]+s[None,:])/(n-2)
    z+=s.sum()/((n-1)*(n-2))
    np.fill_diagonal(z,0.)
    return unit(z)
def dots(p,x,y,w,values,c):
    # Deterministic jitter. Horizontal positions equal actual simulated scores.
    for i,v in enumerate(values):
        g=x+(v+.2)/1.25*w
        j=((i*37+17)%127)/127-.5
        p.dot(g,y+j*67,3.8,color([white,c],.72))
    g=x+(mean(values)+.2)/1.25*w
    p.path([(g-10,y),(g,y-11),(g+10,y),(g,y+11)],ink,white,2,True)
def graph(p,x,y,k):
    n=len(k)
    pts=[(x+111*math.cos(math.pi/4*i-.5*math.pi),y+111*math.sin(math.pi/4*i-.5*math.pi)) for i in range(n)]
    edges=sorted((abs(k[i,j]),i,j) for i in range(n) for j in range(i))
    for v,i,j in edges:
        c=F if k[i,j]<0 else S
        p.line(*pts[i],*pts[j],color([white,c],.1+.9*math.sqrt(v/abs(k).max())),1.3+8.5*v/abs(k).max())
    for i,(a,b) in enumerate(pts):
        p.dot(a,b,16,white,ink,2)
        p.label(a,b,str(i+1),21,ink,True)
def fig(lang):
    p=Art('03_kernel_controls',1370,lang);t=p.tr
    data=json.loads((ROOT.parent/'synthetic_raw.json').read_text())
    samples=data['synthetic']['simulations']
    rng=np.random.default_rng(20261221)
    # Match RNG state of the archived synthetic study before the Gaussian control.
    for n in [4,5,6,7]:
        for _ in range(3):
            for k in [3,31]:rng.normal(size=(n,k))
    x,y=[gram(rng.standard_normal((32,1536))) for _ in range(2)]
    assert abs((x*y).sum()-samples[0]['full'])<1e-9
    assert abs((u(x)*u(y)).sum()-samples[0]['u'])<1e-9
    p.group('gaussian_kernels')
    p.title('a',27,42,'独立高维特征的自相似结构','Independent high-dimensional inputs',897)
    p.label(29,107,t('32 名模拟个体，每个模态 1,536 维','32 simulated samples, 1,536 features per modality'),25,mute,False,'start')
    for i,k in enumerate([x,y]):
        xc=219+i*402
        p.label(xc,166,'X' if i==0 else 'Y',28,navy,True)
        p.mat(xc-96,203,192,k,div,-.2,.2)
        p.mat(xc-96,463,192,u(k),div,-.1,.1,True)
    p.label(419,257,t('普通对齐','Full alignment'),24,mute,True,limit=194)
    p.label(419,311,fmt(samples[0]['full']),39,coral,True)
    p.label(419,520,t('去对角对齐','U alignment'),24,mute,True,limit=194)
    p.label(419,574,fmt(samples[0]['u']),39,teal,True)
    for xx in (219,621):p.arrow(xx,407,xx,451,mute,2.8,11)
    for y0,i in [(290,0),(550,1)]:
        for k in range(70):
            p.rect(770,y0+61-k*1.8,17,2.1,color(div,k/69))
        for j,z in enumerate([.2,.0,-.2] if not i else [.1,0,-.1]):
            p.label(800,y0-61+j*62,fmt(z),20,mute,False,'start')
    p.line(910,25,910,670,border)
    p.group('controls')
    p.title('b',944,42,'独立噪声与共享信号','Noise and shared signal',824)
    p.label(947,108,t('每组 128 次模拟，菱形为均值','128 simulations per group. Diamonds indicate means.'),24,mute,False,'start',805)
    x0=1190;w=450
    p.label(1717,173,t('均值','Mean'),24,mute,True)
    for v in (0,.5,1):
        xk=x0+w*(v+.2)/1.25
        p.line(xk,202,xk,621,border,1.7)
        p.label(xk,650,fmt(v),23,mute)
    p.label(950,178,t('普通对齐','Full alignment'),27,ink,True,'start')
    p.label(950,422,t('去对角对齐','U alignment'),27,ink,True,'start')
    for key,y0 in [('full',248),('u',496)]:
        for j,(kind,c) in enumerate([('independent',indigo),('shared',teal)]):
            vs=[a[key] for a in samples if a['case']==kind]
            y1=y0+j*89
            p.label(947,y1,t('独立噪声','Independent') if not j else t('共享信号','Shared signal'),25,c,True,'start',209)
            dots(p,x0,y1,w,vs,c)
            p.label(1717,y1,fmt(mean(vs)),27,c,True)
    p.line(947,376,1771,376,'#E2E8EC',1.4)
    p.line(25,700,1774,700,border)
    p.group('xor')
    p.title('c',27,753,'均衡二元异或的正例','Positive control with balanced XOR',874)
    p.label(29,816,t('四种输入组合各重复 8 次','Eight replicates of each of the four input pairs'),24,mute,False,'start',830)
    w=np.array([-1,-1,1,1])
    r=np.array([-1,1,-1,1])
    z=w*r
    assert not np.dot(w,z) and not np.dot(r,z)
    kx,ky,kz=[gram(np.repeat(a,8)[:,None]) for a in [w,r,-z]]
    add=unit(kx+ky)
    h32=np.eye(32)-1/32
    pr=unit(h32@(kx*ky)@h32)
    axor,pxor=[(v*kz).sum() for v in [add,pr]]
    assert abs(axor-data['balanced_binary']['additive_xor'])<1e-10
    assert abs(pxor-data['balanced_binary']['product_xor'])<1e-10
    for j,(v,nm,c) in enumerate([(w,'W',W),(r,'R',R),(-z,'XOR',S)]):
        y0=907+j*92
        p.label(140,y0,nm,28,c,True,'end')
        for i,val in enumerate(v):
            x0=246+i*164
            p.rect(x0-71,y0-36,142,72,c if val>0 else color([white,c],.11),c,2.2,11)
            p.label(x0,y0,'1' if val>0 else '0',31,
                    white if val>0 else c,True)
    p.line(173,1043,810,1043,mute,1.5)
    p.label(442,1194,t('与异或目标核的对齐','Alignment with the XOR target kernel'),25,mute)
    p.label(248,1263,t('加性核','Additive')+'   '+fmt(axor),30,navy,True)
    p.label(665,1263,t('乘积核','Product')+'   '+fmt(pxor),30,coral,True)
    p.line(446,1239,446,1289,border)
    p.line(910,724,910,1344,border)
    p.group('equidistant')
    p.title('d',944,753,'RNA 样本两两等距的反例','Counterexample with equidistant RNA',828)
    p.label(945,816,t('乘积核的患者对关系与病理核完全反向','The product and WSI pair components have opposite signs.'),24,mute,False,'start',819)
    rng=np.random.default_rng([20261221,1])
    n=8
    h=np.eye(n)-1/n
    wsi=unit(gram(rng.normal(size=(n,1536)))+gram(abs(rng.normal(size=(n,1536)))))
    product=unit(h@(wsi*unit(h))@h)
    assert abs((wsi*product).sum()-data['product'][0]['full_w'])<1e-9
    assert np.max(np.abs(u(wsi)+u(product)))<1e-10
    for x1,k,nm in [(1158,wsi,t('病理核','WSI kernel')),(1567,product,t('乘积核','Product kernel'))]:
        p.label(x1,882,nm,26,ink,True)
        graph(p,x1,1053,u(k))
    p.label(1363,1053,fmt((u(wsi)*u(product)).sum()).replace('-','−'),32,ink,True)
    p.label(1363,1005,t('U 对齐','U alignment'),22,mute)
    for i,(k,c) in enumerate([(t('正关系','Positive'),S),(t('负关系','Negative'),F)]):
        x1=1108+304*i
        p.line(x1,1244,x1+51,1244,c,7)
        p.label(x1+66,1244,k,25,ink,False,'start')
    p.label(1352,1317,t('线越粗，关系的绝对值越大','Thicker edges indicate larger absolute values.'),23,mute)
    p.finish()
if __name__=='__main__':
    for lg in ['zh','en']:fig(lg)
