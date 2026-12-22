"""Rebuild vector and raster figures directly from checked unrounded results."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statistics import mean
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from summarize import HERE, load, collect, fmt, ORDER
from analyze_crossed import grids, pct

ink="#172F43"
gray="#546879"
rule="#DFE6EA"
green="#007B73"
blue="#315993"
orange="#C4512C"
neutral="#C1CBD3"
mid="#E4AA5D"
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
                     "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":rule,
                     "axes.titleweight":"bold","xtick.color":gray,"ytick.color":ink,
                     "axes.unicode_minus":False,"svg.fonttype":"path","pdf.fonttype":42,
                     "savefig.facecolor":"white","legend.frameon":False,
                     "axes.spines.right":False,"axes.spines.top":False,
                     "axes.spines.left":False,"axes.axisbelow":True})


def axis(ax,labels,lim,ticks):
    ax.set_yticks(range(len(labels)),labels,fontsize=11)
    ax.set_ylim(len(labels)-.52,-.52)
    ax.set_xticks(ticks)
    ax.set_xlim(*lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x)))
    ax.tick_params(axis="both",length=0,pad=7)
    ax.grid(axis="x",color=rule,lw=.7)


def title(ax,tag,s):
    ax.text(0,1.24,tag,transform=ax.transAxes,fontsize=14,weight="bold",color=green)
    ax.text(.072,1.24,s,transform=ax.transAxes,fontsize=12.2,weight="bold")


def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(HERE/(name+'.'+ext),dpi=175,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def geometry(d):
    a,p=collect(d)
    b,_=collect(d,True)
    fig,axes=plt.subplots(2,2,figsize=(12.6,8.35))
    fig.subplots_adjust(left=.093,bottom=.115,right=.975,top=.80,hspace=.79,wspace=.27)
    fig.text(.04,.962,"BLCA 验证患者的关系保持与乘积目标对齐",fontsize=19,weight="bold")
    fig.text(.04,.919,"UNI2-h   /   W5   /   固定 E60   ·   五折共 380 人，每折 76 人   ·   各折等权",fontsize=10.6,color=gray)
    ax=axes[0,0]
    axis(ax,list(ORDER),(0,1.10),[0,.25,.5,.75,1.])
    title(ax,"A","普通对齐的三个来源")
    parts=[('common','置换基线',neutral),('radial','对角强度',mid),('pair','患者对关系',green)]
    ax.legend(handles=[Patch(color=color,label=l) for k,l,color in parts],
              loc="lower left",bbox_to_anchor=(-.02,1.02),ncol=3,fontsize=9.4,borderaxespad=0,handlelength=1.2,columnspacing=1.5)
    for i,key in enumerate(ORDER):
        left=0.
        for val,_,color in parts:
            x=a[key][val]
            ax.barh(i,x,left=left,color=color,height=.54)
            if x>.115:
                ax.text(left+x/2,i,fmt(x),va="center",ha="center",fontsize=9,
                        color="white" if val=="pair" else ink)
            left+=x
        ax.text(left+.017,i,fmt(left),va="center",fontsize=10,weight="bold")
        if key=="S":
            ax.annotate("患者对 "+fmt(a[key]["pair"]),xy=(left-a[key]["pair"]/2,i+.15),
                        xytext=(left+.117,i+.30),fontsize=8.5,color=green,va="center",
                        arrowprops=dict(arrowstyle="-",lw=.8,color=green,connectionstyle="angle,angleA=180,angleB=90,rad=1"))
    ax=axes[0,1]
    axis(ax,list(ORDER),(0,1.08),[0,.25,.5,.75,1.])
    title(ax,"B","去对角关系对齐与样本量")
    ax.legend(handles=[Line2D([],[],marker=m,ls="",color=c,label=l)
                       for m,c,l in [('o',blue,'整折 76 人'),('D',orange,'每次抽 32 人')]],
              loc="lower left",bbox_to_anchor=(-.03,1.02),ncol=2,fontsize=9.5,borderaxespad=0)
    for i,key in enumerate(ORDER):
        for dy,r,m,col in [(-.165,a,'o',blue),(.165,b,'D',orange)]:
            z=r[key]['u']
            ax.hlines(i+dy,0,z,color=col,lw=1.9)
            ax.plot(z,i+dy,m,color=col,ms=6)
            ax.text(z+.026,i+dy,fmt(z),color=col,va='center',fontsize=9.4)
    ax=axes[1,0]
    axis(ax,list(ORDER),(0,.88),[0,.2,.4,.6,.8])
    title(ax,"C","前 5 名近邻的重合比例")
    ax.text(0,1.065,"竖虚线为随机基线 0.067，横线为五折范围，圆点为均值",transform=ax.transAxes,fontsize=9.3,color=gray)
    ax.axvline(5/75,ls="--",lw=1.6,color=gray)
    for i,key in enumerate(ORDER):
        vals=[f["scores"][key]["nn"] for f in d["folds"]]
        ax.hlines(i,min(vals),max(vals),lw=3,color=green)
        ax.scatter([a[key]["nn"]],[i],s=60,c=green,zorder=4)
        ax.text(max(vals)+.025,i,fmt(a[key]["nn"]),va="center",color=green,weight="bold")
    ax=axes[1,1]
    axis(ax,["折 "+str(k) for k in range(5)]+["均值"],(0,.33),[0,.1,.2,.3])
    title(ax,"D","扣除 W、R 两个核后的乘积对齐")
    ax.text(0,1.065,"蓝色为 F，橙色为 S。每条线连接同折的两种表征",transform=ax.transAxes,fontsize=9.3,color=gray)
    for i,z in enumerate([f["product"] for f in d["folds"]]+[p]):
        f=z["F"]["partial"]
        s=z["S"]["partial"]
        ax.hlines(i,f,s,color=neutral if i!=5 else ink,lw=2.5)
        ax.scatter([f,s],[i,i],s=45,c=[blue,orange],zorder=4)
        kw=dict(va='center',fontsize=9.0,weight="bold" if i==5 else "normal")
        ax.text(f-.008,i,fmt(f),ha='right',color=blue,**kw)
        ax.text(s+.008,i,fmt(s),color=orange,**kw)
    fig.text(.04,.017,"W、R、F 使用各自的 Offdiag 目标，S 的去对角结果仅作诊断。32 人子集每折抽取 64 次。图 D 衡量核矩阵之间的关系，不能直接推断预后增益。",
             fontsize=9.4,color=gray)
    save(fig,"geometry")


def crossed(folds):
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.8),gridspec_kw={"width_ratios":[1.2,1]})
    fig.subplots_adjust(left=.080,right=.966,top=.71,bottom=.21,wspace=.32)
    fig.text(.036,.941,"S 表征对病理与 RNA 的组合更敏感，生存头输出以单模态主效应为主",fontsize=17.2,weight="bold")
    fig.text(.036,.868,"BLCA   /   W5   /   固定 E60   ·   5 折，每折 76 × 76 个组合   ·   FP32 推理，无参数更新",fontsize=10.3,color=gray)
    lab=["折 "+str(i) for i in range(5)]+["均值"]
    for j,(ax,fields,cols,caption,legend) in enumerate(zip(axes,
            [('F','S'),('logits','risk')],[(blue,orange),(green,gray)],
            ['表征方差中的交互占比','预测输出方差中的交互占比'],
            [('融合分支 F','协同分支 S'),('四段线性输出','最终风险')])):
        ax.text(0,1.19,'AB'[j],transform=ax.transAxes,fontsize=14,weight="bold",color=green)
        ax.text(.074,1.19,caption,transform=ax.transAxes,fontsize=12.4,weight="bold")
        lo,hi,ticks= [(0,.155,[0,.03,.06,.09,.12,.15]),(0,.020,[0,.005,.010,.015,.020])][j]
        axis(ax,lab,(lo,hi),ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:pct(v)))
        ax.tick_params(axis="x",labelsize=8.6)
        ax.legend(handles=[Patch(color=c,label=t) for c,t in zip(cols,legend)],ncol=2,
                  loc='lower left',bbox_to_anchor=(-.022,1.005),fontsize=9.8,borderaxespad=0)
        ax.axhspan(4.55,5.5,color='#F0F5F6',zorder=-2)
        for b,dy,col in zip(fields,[-.18,.18],cols):
            arr=[f[b]['cls']['wr'] if j==0 else f[b]['wr'] for f in folds]
            for i,val in enumerate(arr+[mean(arr)]):
                ax.barh(i+dy,val,height=.235,color=col)
                ax.text(val+.013*hi,i+dy,pct(val),va='center',color=col,fontsize=9.0,
                        weight='bold' if i==5 else 'normal')
    fig.text(.036,.071,"每一列都按自身输出的总方差归一化，两图横轴尺度不同。风险经非线性变换得到，可能产生额外交互。",fontsize=9.7,color=gray)
    fig.text(.036,.015,"交叉组合用于分析模型如何响应输入。错配组合不代表实际患者，这些比例不能解释为生存预测增益。",fontsize=9.7,color=gray)
    save(fig,"crossed")


if __name__=="__main__":
    geometry(load()[0])
    crossed(grids())
