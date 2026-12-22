"""Rebuild tables and validate unrounded aggregate-only records."""
from pathlib import Path
import json
from decimal import Decimal as D, ROUND_HALF_UP
from statistics import mean
import math
from geometry_study import SHA, SEED, REPS, SUBSETS, KNN, check

HERE=Path(__file__).resolve().parent
ORDER="WRFS"
def fmt(x):
    value=D(str(x)).quantize(D('.001'),rounding=ROUND_HALF_UP)
    return format(abs(value) if value==0 else value,'.3f')


def table(head, rows):
    return '\n'.join('| '+' | '.join(row)+' |' for row in [head,['---']+['---:']*(len(head)-1),*rows])


def load():
    data=json.loads((HERE/'blca_e60.json').read_text(encoding='utf-8'))
    c=json.loads((HERE/'synthetic_raw.json').read_text(encoding='utf-8'))
    check((data['seed'],data['sha'],data['subsets'],data['permutations'],data['knn'],data['epoch'])==
          (SEED,SHA,SUBSETS,REPS,KNN,60), "drift")
    folds=data["folds"]
    check([r['fold'] for r in folds]==list(range(5)), "folds")
    check(data['checks']['exhaustive']==17712 and data['checks']['inference'] and
          data['checks']['geometry_error']<2e-5, "synthetic")
    for f in folds:
        check(len(f["subsets"])==64 and f["n"]==76 and f["risk_error"]<1e-8 and
              f["loss_error"]<2e-5 and len(f["hashes"])==4, "fold validation")
        for s in [f]+f["subsets"]:
            for b in ORDER:
                a=s["scores"][b]
                check(abs(a["full"]-a["common"]-a["radial"]-a["pair"])<1e-10, "sum")
                check(abs(a["pair"]-a["u_same_target"]*a["pair_capacity"])<1e-10, "pair")
                if b in 'RS':
                    check(abs(a["u"]-a["u_same_target"])<1e-10, "target")
            for b in "SF":
                check(abs(s['product'][b]['partial'])<=1.00000001,'residual')
    return data,c


def collect(data, sub=False):
    out={}
    products={}
    def avg(get):
        return mean(mean(get(a) for a in f['subsets']) if sub else get(f) for f in data['folds'])
    for b in ORDER:
        keys=['full','common','radial','pair','pair_capacity','u_same_target','u','target_cos']
        if not sub:
            keys+=['nn','nn_null','effective_rank','pc1','participation','null_sd']
        out[b]={key:avg(lambda a:a['scores'][b][key]) for key in keys}
        if not sub:
            for name in ['shuffle_full','shuffle_u']:
                for key in ('mean','sd','q95'):
                    out[b][name+'_'+key]=avg(lambda a:a['scores'][b][name][key])
    for b in "FS":
        products[b]={key:avg(lambda a:a['product'][b][key])
                     for key in ('w','r','product','partial','residual_energy')}
    for key in ['product_residual_energy','F_S']:
        products[key]=avg(lambda a:a['product'][key])
    return out,products


def make_tables(data,c):
    tables=['# 可复算的汇总表','按各折分别计算后等权平均。32 人子集在折内先平均，再对五折取均值。所有指标在显示前保留原精度，表中相加可能有舍入差异。']
    for sub in (False,True):
        scores,prod=collect(data,sub)
        tables.append('## '+('每折 64 次随机抽取 32 人' if sub else '每折全部 76 名验证患者'))
        tables.append(table(['分支','完整对齐','公共项','对角强度项','患者对项','同目标 U 对齐','分支 U 对齐','两种目标余弦'],
                             [[b,*[fmt(scores[b][key]) for key in ['full','common','radial','pair','u_same_target','u','target_cos']]] for b in ORDER]))
        tables.append('分支 U 对齐采用正式包的 W、R、F 目标。S 列使用原乘积目标的 U 残差，仅作诊断。')
        tables.append(table(['输出','对 W 残差','对 R 残差','对乘积残差','扣除两核后的对齐','输出剩余能量占比'],
                             [[b,*map(fmt,prod[b].values())] for b in 'FS']))
        tables.append('乘积残差扣除 W、R 后的剩余能量占比为 '+fmt(prod['product_residual_energy'])+'。F 与 S 的 U 对齐为 '+fmt(prod['F_S'])+'。')
        if not sub:
            tables.append(table(['分支','普通置换均值','普通置换 SD','理论 SD','U 置换均值','U 置换 SD','近邻重合','有效秩','第一主成分占比','参与率'],
               [[b,*[fmt(scores[b][key]) for key in ['shuffle_full_mean','shuffle_full_sd','null_sd','shuffle_u_mean','shuffle_u_sd','nn','effective_rank','pc1','participation']]] for b in ORDER]))
            tables.append('近邻随机基线为 '+fmt(KNN/75)+'。U 置换理论标准差为 '+fmt(math.sqrt(2/(76*73)))+'。置换标准差列为折内标准差的均值。')
    tables.append('## 逐折复核')
    tables.append(table(['分支','折号','完整对齐','公共项','对角强度项','患者对项','分支 U','U 置换 95% 分位','置换达到或超出实测的次数','近邻重合'],
        [[b,str(f['fold']),*[fmt(x[k]) for k in ['full','common','radial','pair','u']],fmt(x['shuffle_u']['q95']),str(x['shuffle_u']['ge']),fmt(x['nn'])]
         for b in ORDER for f in data['folds'] for x in [f['scores'][b]]]))
    tables.append(table(['折号','F 与 S 的 U 对齐','F 扣除两核后的对齐','S 扣除两核后的对齐','乘积剩余能量占比'],
       [[str(f['fold']),fmt(z['F_S']),fmt(z['F']['partial']),fmt(z['S']['partial']),fmt(z['product_residual_energy'])]
         for f in data['folds'] for z in [f['product']]]))
    tables.append('## 合成检验')
    tables.append(table(['输入','完整对齐','公共项','对角强度项','患者对项','U 对齐'],
       [[tag,*[fmt(mean(t[k] for t in c['synthetic']['simulations'] if t['case']==key))
               for k in ('full','common','radial','pair','u')]] for tag,key in [('独立噪声','independent'),('共享五维信号','shared')]]))
    tables.append(table(['批量','混合系数','W 与乘积普通对齐','公共项','W 与乘积 U 对齐','W 未解释的残差能量占比'],
        [[str(n),fmt(a),*[fmt(mean(t[k] for t in c['product'] if t['n']==n and t['mixture']==a))
                               for k in ('full_w','common','u_w','unexplained_by_w')]] for n in (8,16,32,76) for a in (0,.05,.25,1)]))
    tables.append('混合系数为 0 时 RNA 核对应等距样本，为 1 时对应独立高斯特征的中心核。每个配置重复 64 次。')
    return '\n\n'.join(tables)+'\n'


if __name__=='__main__':
    d,c=load()
    text=make_tables(d,c)
    (HERE/'TABLES.md').write_text(text,encoding='utf-8')
    print(text)
    print('risk error bound',max(x['risk_error'] for x in d['folds']),
          'loss error bound',max(x['loss_error'] for x in d['folds']),'peak bytes',d['device_peak'])
