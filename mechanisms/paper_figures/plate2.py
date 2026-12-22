from vector import *
def top(p):
    t=p.tr
    p.group('paired_design')
    p.title('a',27,39,'折内全交叉配对','All combinations within a fold',735)
    for j in range(4):
        x=283+j*75;y=160+j*75
        slide(p,155,y,.62)
        transcript(p,x,99,.40)
        for i in range(4):
            p.rect(249+i*75,y-33,67,67,'#D7EDE9' if i==j else '#EEF2F6',None,r=5)
            p.ell(282+i*75,y-9,14,9,color([white,W],.47+.175*j),W,1.0)
            q=282+i*75
            p.path([(q-18,y+14),(q-12,y-6,q+8,y+28,q+19,y+8)],None,color([white,R],.56+.14*i),5)
            if i==j:p.rect(q-33,y-33,67,67,None,teal,3,5)
    p.label(156,99,'RNA',24,teal,True)
    p.label(49,273,t('病理输入','WSI input'),25,W,True,rot=-90)
    p.line(552,161,575,161,teal,2)
    p.label(591,152,t('原始配对','Matched'),25,teal,True,'start',150)
    p.label(591,187,'76',27,ink,False,'start')
    p.line(552,239,575,239,mute,2)
    p.label(591,239,t('交叉错配','Recombined'),24,mute,True,'start',152)
    p.label(591,276,'5,700',27,ink,False,'start')
    p.label(645,344,t('每折','Per fold'),23,mute)
    p.label(645,382,'76 × 76',31,ink,True)
    p.line(762,24,762,440,border)
    p.group('factorization')
    p.title('b',795,39,'双重中心化提取非加性响应','Double centering isolates interaction',972)
    a=np.array([-.36,-.25,-.18,-.04,.04,.18,.25,.36])
    row=np.tile(a[:,None],(1,8)); col=np.tile(a[None,:],(8,1))
    mix=np.outer(np.array([-.28,-.40,-.32,.12,.26,.21,.34,.07]),np.array([.8,.6,.2,-.4,-.6,-.9,-.3,.6]))
    mix=mix-mix.mean(0,keepdims=True)-mix.mean(1,keepdims=True)+mix.mean()
    add=row+col
    for i,(x,m,z,e) in enumerate([(895,add+mix,'中心化响应','Centered output'),(1151,row,'病理主效应','WSI effect'),(1407,col,'RNA 主效应','RNA effect'),(1663,mix,'交互残差','Interaction')]):
        p.mat(x-94,121,188,m,div,-.85,.85,False,1.4)
        p.label(x,349,t(z,e),25,ink,i==3,limit=226)
        if i<3:p.label(x+128,214,'=' if not i else '+',41,mute)
    p.label(1282,414,t('示意图中的行与列分别代表病理和 RNA 输入','Schematic. Rows indicate WSI inputs and columns indicate RNA inputs.'),23,mute,limit=966)
    p.line(28,468,1770,468,border)


def response(lang,g,limit=.50):
    p=Art('02_cross_modal_response',1556,lang)
    t=p.tr
    top(p)
    p.group('empirical_grids')
    p.title('c',27,520,'交叉配对下的交互强度','Local interaction energy',680)
    p.label(742,519,t('第 0 折   ·   每格 16 种组合','Fold 0   /   16 combinations per cell'),24,mute,False,'start',475)
    p.legend(1305,493,389,fire,['0.000%',pct((math.sqrt(1+1000*limit)-1)/1000),pct(limit)],21)
    folds=g['folds']
    names=[('F','F 融合表征','Fusion CLS (F)',F),('S','S 协同表征','Interaction CLS (S)',S),('head','四段线性输出','Four logits',ink),('risk','生存风险','Survival risk',ink)]
    for i,(b,z,e,c) in enumerate(names):
        x=282+418*i
        a=np.asarray(folds[0]['figures']['grid'][b])
        p.label(x,603,t(z,e),28,c,True)
        p.mat(x-165,640,330,np.log1p(1000*a),fire,0,math.log1p(1000*limit),False,0)
        p.label(x,1006,t('折内均值 ','Fold mean ')+pct(a.mean()),26,c,True)
    p.label(48,805,t('病理分组','WSI groups'),24,mute,rot=-90)
    p.label(909,1054,t('横轴为 RNA 分组。四图按各自总方差归一化，采用统一的对数色标与分组顺序。','Columns show RNA groups. Shared order and log color scale. Each map uses its own total variance.'),23,mute,limit=1690)
    p.line(27,1098,1772,1098,border)
    p.group('paired_folds')
    p.title('d',27,1150,'表征交互占比的同折比较','Interaction fraction by fold',825)
    p.line(877,1125,877,1532,border)
    p.dot(655,1150,10,F);p.label(686,1150,'F',26,F,True)
    p.dot(748,1150,10,S);p.label(779,1150,'S',26,S,True)
    ax0,ax1=163,808
    loc=lambda v:ax0+v/.15*(ax1-ax0)
    for i in range(4):
        x=loc(i*.05)
        p.line(x,1200,x,1487,'#E0E6EC')
        p.label(x,1517,pct(i*.05),21,mute)
    for i,u in enumerate(folds):
        y=1230+58*i
        f,s=[u[k]['cls']['wr'] for k in 'FS']
        p.label(28,y,t('折 ','Fold ')+str(i),24,mute,False,'start')
        p.line(loc(f),y,loc(s),y,'#A5B8C8',4)
        for v,c in ((f,F),(s,S)):p.dot(loc(v),y,11,c,white,2.4)
    p.group('variance')
    p.title('e',913,1150,'五折平均方差构成','Mean variance composition over five folds',862)
    pal=[W,R,'#EDAB49']
    for x,z,e,c in zip([1099,1314,1514],['病理','RNA','交互'],['WSI','RNA','Interaction'],pal):
        p.rect(x,1202,24,21,c,r=3)
        p.label(x+38,1212,t(z,e),24,mute,False,'start')
    for j,b in enumerate(['F','S','logits','risk']):
        y=1275+76*j
        vals=[mean(x[b]['cls'][k] if b in 'FS' else x[b][k] for x in folds) for k in ['w','r','wr']]
        p.label(1007,y,b if b in 'FS' else (t('线性输出','Logits') if b=='logits' else t('风险','Risk')),23,ink,True,'end',97)
        left=1038
        for k,(v,c) in enumerate(zip(vals,pal)):
            p.rect(left,y-17,589*v,34,c)
            if v>.17:p.label(left+589*v/2,y,pct(v),22,white,True)
            elif k==1:
                p.line(left+589*v/2,y+17,left+589*v/2,y+23,teal,2)
                p.label(left+589*v/2,y+36,pct(v),21,teal,True)
            left+=589*v
        p.label(1760,y,pct(vals[2]),24,'#98560C',True,'end')
    p.finish()


if __name__=='__main__':
    g=json.loads((ROOT/'plot_data.json').read_text())
    for lang in ['zh','en']:response(lang,g)
