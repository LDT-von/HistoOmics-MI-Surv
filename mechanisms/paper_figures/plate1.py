from vector import *
def inputs(p):
    t=p.tr
    p.group('inputs')
    p.title('a',27,39,'固定 E60 的四路患者表征','Frozen E60 representations',824)
    slide(p,125,124,.95)
    transcript(p,125,254,.95)
    p.label(125,196,t('病理切片','WSI'),24,W,True)
    p.label(125,316,'RNA',24,R,True)
    # Three paths share one pooling parameter set. S has independent parameters.
    for y,c in [(124,W),(253,R)]:
        p.line(213,y,274,y,c,3)
        p.dot(257,y,5,c)
    for y,y0,c in [(124,105,W),(253,267,R)]:
        p.path([(268,y),(322,y,322,y0,391,y0)],None,c,3)
        p.arrow(384,y0,421,y0,c,3,11)
    for j,y in enumerate((159,213)):
        for r,y0,c in [(-7,124,W),(7,253,R)]:
            p.path([(257,y0),(292,y0,284+j*35,y+r,392,y+r)],None,c,2.5)
            p.arrow(387,y+r,421,y+r,c,2.5,10)
    for j,k in enumerate('WFSR'):
        y=105+54*j
        col=coral if k=='S' else navy
        p.rect(429,y-21,139,42,color([white,col],.075),col,2,7)
        name=t('独立','Separate') if k=='S' else t('共享','Shared')
        p.label(498,y,name,23,col,True)
        p.arrow(576,y,607,y,col,2.6,11)
        p.label(635,y,k,29,colors[k],True)
        tokens(p,754,y,colors[k],10)
    p.label(468,316,t('池化器参数','Pool weights'),22,mute)
    p.label(741,315,t('投影前 CLS','Pre-projection CLS'),22,mute,False,limit=223)
    p.line(876,25,876,326,border,1.7)
    p.group('correspondence')
    p.title('b',915,39,'固定输入，只改变患者对应','Keep inputs fixed and permute output identities',860)
    pts=[(0,8),(35,-34),(45,21),(86,-14),(105,34),(132,0)]
    pal=['#4272B4','#2B937C','#D69926','#C05938','#8165AC','#438DA2']
    def graph(x,y,index):
        q=[(x+a*1.10,y+b*1.14) for a,b in pts]
        for i,j in [(0,1),(0,2),(1,2),(1,3),(2,3),(2,4),(3,4),(3,5),(4,5)]:
            p.line(*q[i],*q[j],color(['#D1DBE3','#6D849C'],((i+j)%5)/5),2.8+(i*j%3))
        for i,(a,b) in enumerate(q):p.dot(a,b,12,pal[index[i]],white,2.2)
    for j,idx in enumerate([range(6),[3,2,5,1,0,4]]):
        x=944+447*j
        graph(x,166,range(6));graph(x+238,166,idx)
        p.label(x+74,95,t('输入','Input'),23,mute)
        p.label(x+310,95,t('表征','Output'),23,mute)
        p.arrow(x+178,166,x+210,166,teal if not j else coral,3,11)
        p.label(x+195,245,t('原始身份','Matched identities') if not j else t('错配身份','Shuffled identities'),26,teal if not j else coral,True)
    p.label(1346,307,t('每个颜色代表一名患者，图中的连线表示相似性','Node color indicates identity. Edges show similarity.'),23,mute,False,limit=800)
    p.line(24,351,1774,351,border,2)


def density(p,x,y,side,z):
    # Log-scaled binned counts. White signifies no observations.
    q=side/60
    for i,j in np.argwhere(z>0):
        v=math.log1p(z[i,j])/math.log1p(200)
        p.rect(x+i*q,y+(59-j)*q,q+.13,q+.13,color(seq,v))
    p.rect(x,y,side,side,None,border,1.25)
    for i in range(12):
        p.line(x+side*i/12,y+side-side*i/12,x+side*(i+.47)/12,y+side-side*(i+.47)/12,'#9EB1BF',1.55)


def fig(lang,d,orig):
    p=Art("01_patient_relations",1670,lang);t=p.tr
    inputs(p)
    p.title('c',27,395,'同一顺序下的患者对关系','Patient relations in a fixed order',920)
    p.title('d',1061,395,'全部五折的患者对密度','Pair density across five folds',716)
    p.label(28,449,t('第 0 折   ·   19 组，每组 4 人','Fold 0   /   19 groups of four'),24,mute,False,'start',477)
    p.label(590,448,t('关系强度','Similarity'),22,mute,False,'end',160)
    p.legend(646,431,309,div,['−1.500','0.000','1.500'],21)
    p.label(1070,450,t('每格患者对数','Pairs per bin'),23,mute,False,'start',244)
    p.legend(1328,431,373,seq,['0','13','200'],21)
    for x,z,e in [(303,'输入目标','Input target'),(586,'表征','Output'),(869,'错配表征','Shuffled output'),
                (1240,'原始对应','Matched'),(1585,'身份置换','Shuffled')]:
        p.label(x,512,t(z,e),26,ink,True)
    p.line(1030,374,1030,1635,border,1.6)
    for j,(key,z,e) in enumerate([('W','病理','WSI'),('R','转录组','RNA'),('F','融合','Fusion'),('S','协同','Interaction')]):
        p.group('branch_'+key)
        y=548+267*j
        p.label(85,y+89,key,46,colors[key],True)
        p.label(85,y+137,t(z,e),25,mute,False,limit=142)
        a=d['folds'][0]['figures']['relations'][key]
        for i,name in enumerate(['target','cls','shuffle']):
            p.mat(303+283*i-111,y,222,a[name],div,-1.5,1.5,True)
        for i,name in enumerate(['hist','sh_hist']):
            total=np.sum([np.array(f['figures']['relations'][key][name]) for f in d['folds']],0)
            assert total.sum()==14250
            x=1240+i*345
            density(p,x-106,y-4,212,total)
            q=mean(b['scores'][key]['u'] if i==0 else d['folds'][b['fold']]['figures']['relations'][key]['shuffle_u'] for b in orig['folds'])
            p.label(x,y+229,'U = '+fmt(q),24,colors[key] if not i else mute,True)
        if j<3:p.line(30,y+249,1012,y+249,'#E0E6EB',1.35);p.line(1115,y+249,1767,y+249,'#E0E6EB',1.35)
    p.label(1080,1052,t('表征相似度  (−3.000 ~ 3.000)','Output similarity  (−3.000 to 3.000)'),23,mute,rot=-90)
    p.label(1418,1632,t('输入相似度  (−3.000 ~ 3.000)','Input similarity  (−3.000 to 3.000)'),24,mute)
    p.label(516,1632,t('各行按输入目标独立排序，隐藏组内单元','Order follows the input within each row. Within-group cells are hidden.'),22,mute,limit=981)
    p.finish()
if __name__=='__main__':
    d=json.loads((ROOT/'plot_data.json').read_text())
    orig=json.loads((ROOT.parent/'blca_e60.json').read_text())
    for lg in ['zh','en']:fig(lg,d,orig)
