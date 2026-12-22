"""Validation and aggregate-only output of the fixed W5 response grid."""
import json
from statistics import mean
from summarize import HERE, table, fmt, load, check, SHA


def grids():
    g=json.loads((HERE/'blca_crossed.json').read_text(encoding='utf8'))
    d,_=load()
    check(g['package']==SHA and g['precision']=='float32' and g['epoch']==60,"protocol")
    folds=g['folds']
    for u,v in zip(folds,d['folds'],strict=True):
        check(u['grid']==76**2 and all(u[k]==v[k] for k in ['fold','hashes','manifest']),"match")
        check(abs(u['identity']['residual_fraction']-v['product']['product_residual_energy'])<1e-8,
              "independent geometry mismatch")
        check(abs(u['identity']['first_share']+u['identity']['second_share']-1)<1e-10,"expansion")
        check(u['fp32_max_error']<1e-4 and all(u[k]['attn']['kernel_error']<2e-6 for k in 'FS'),"attention")
        check(abs(u['F']['wr_over_total']+u['S']['wr_over_total']+
                  u['interaction_cross_term']-u['logits']['wr'])<1e-9,"head")
        for a in (u["logits"],u["risk"],*[u[b][r] for b in "FS" for r in ("cls","logits")]):
            check(abs(a['w']+a['r']+a['wr']-1)<1e-9,"non-additivity")
    return folds


def pct(x):
    return fmt(100*x)+'%'


def row(x):
    return [x['F']['cls']['wr'],x['S']['cls']['wr'],x['F']['logits']['wr'],x['S']['logits']['wr'],
            x['logits']['w'],x['logits']['r'],x['logits']['wr'],x['risk']['wr']]


def fold_table(folds, headers, getter, format_fn=pct):
    vals=[getter(x) for x in folds]
    return table(['折号']+headers,[[str(i),*map(format_fn,z)] for i,z in enumerate(vals)]+
                 [['五折均值',*map(format_fn,map(mean,zip(*vals)))]])


def report(folds):
    out=['# 交叉输入响应的分解','每折有 76 × 76 个组合，均使用同一个冻结 E60 编码器和原生存头，分析采用 FP32。各列均以折内未舍入数值求五折均值。',
         '## 非加性变化占比及总 logit 的两个主效应',
         fold_table(folds,['F 表征交互','S 表征交互','F 的 logit 交互','S 的 logit 交互',
                           '总 logit 病理主效应','总 logit RNA 主效应','总 logit 交互','风险交互'],row),
         '前四列的分母分别为各自输出的总方差，不能相加。总 logit 的三列使用同一分母，三列之和为 100%。风险通过非线性生存函数计算，可能产生附加交互。',
         '## 两个联合分支的表征变化',
         fold_table(folds,['F 病理主效应','F RNA 主效应','F 交互','S 病理主效应','S RNA 主效应','S 交互'],
                    lambda x:[x[b]['cls'][k] for b in 'FS' for k in ('w','r','wr')]),
         fold_table(folds,['F 总方差','F 交互方差','S 总方差','S 交互方差'],
                    lambda x:[x[b]['cls'][k] for b in 'FS' for k in ('variance','wr_variance')],fmt),
         '表征方差为 1,536 个通道的方差之和。先计算每折占比再平均，因此均值之比与平均占比可不同。',
         '## 以总 logit 方差为同一分母',
         fold_table(folds,['F 交互平方项','S 交互平方项','两倍交互内积','总交互'],
                    lambda x:[x['F']['wr_over_total'],x['S']['wr_over_total'],x['interaction_cross_term'],x['logits']['wr']]),
         '前两项与第三项相加得到总交互。负内积表示两路在部分方向上相互抵消。仅分解已拟合的函数，不重新训练或移除任何分支。',
         '## 每个注意力头分给 RNA 的总权重',
         fold_table(folds,['F 中 RNA 平均权重之和','S 中 RNA 平均权重之和'],
                   lambda x:[x[k]['attn']['rna_mass'] for k in "FS"]),
         '各头的注意力均先在本头的 RNA 词元上求和，再对该折所有组合和 8 个头平均。其余权重由病理词元和 CLS 共同分担。权重不能直接解释为特征贡献。',
         '## 乘积核诊断',
         fold_table(folds,['患者对残差能量占比','扣除两核后保留的患者对能量占比'],
                    lambda x:[x['identity']['pair_energy'],x['identity']['residual_fraction']]),
         fold_table(folds,['一阶项投影系数','乘积余项投影系数','与 W 的 U 对齐','与 R 的 U 对齐'],
                    lambda x:[x['identity'][k] for k in ('first_share','second_share','cos_w','cos_r')],fmt),
         '一阶项与乘积余项对应理论附录命题三。每个投影系数为该项与实际乘积 U 残差的内积除以残差平方范数，允许为负，两者之和为 1。该拆解与最小二乘残差投影回答不同问题。',
         '## 数值检查',
         fold_table(folds,['FP32 对正式混合精度风险平均绝对差','FP32 对正式混合精度风险最大绝对差'],
                    lambda x:[x['native_bf16_mean_risk_difference'],x['native_bf16_max_risk_difference']],fmt),
         '风险绝对差的均值与最大值先在折内计算。实际风险复核使用原混合精度，FP32 交叉输入仅作机制诊断。']
    return '\n\n'.join(out)+'\n'


if __name__=='__main__':
    f=grids()
    t=report(f)
    print(t)
    print('max FP32 reference discrepancy',max(x['fp32_max_error'] for x in f))
    print('max normalized attention discrepancy',max(x[k]['attn']['kernel_error'] for x in f for k in 'FS'))
    (HERE/'CROSSED.md').write_text(t,encoding='utf-8')
