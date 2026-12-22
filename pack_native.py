"""Package only audited cohort/fold summaries. No patient files or network access."""
import csv
import hashlib
import io
import json
from decimal import Decimal
from zipfile import ZipFile, ZIP_DEFLATED

from audit_native_progress import ROOT, ORDER, PACKAGE, audit, check, match_exports, verify_prior
from native_local_io import current
from peak_native import publish


def pack():
    src = ROOT / 'complete' / 'aggregate.json'
    raw = src.read_bytes()
    data = json.loads(raw, parse_float=Decimal)
    result = audit(raw, complete=True)
    match_exports(src.parent, result)
    verify_prior(json.loads(current(ROOT / 'audit' / 'fold_checksums.json').read_bytes()), result)
    check(json.loads(current(ROOT / 'live' / 'aggregate.json').read_bytes(), parse_float=Decimal)['rows']
          == data['rows'], 'Live and final results differ')
    counts = ROOT / 'audit' / 'independent_50.json'
    meta = json.loads(counts.read_bytes())
    check(meta['passed'] and meta['folds'] == 50 and meta['checked_scores'] == 100, 'Risk audit')
    check(meta['cohort'] == meta['distinct_across_cohorts'] == meta['rna_compared'] == 4760
          and meta['events'] == 1117, 'Patient coverage')
    check([r['cancer'] for r in meta['cohorts']] == ORDER, 'Unexpected cohorts')
    for m, row in zip(meta['cohorts'], result['cohorts'][:10], strict=True):
        check(m['folds'] == 5 and m['checked_scores'] == 10 and m['events'] == int(row[3])
              and m['cohort'] == m['rna_compared'] == int(row[2]), 'Cohort coverage')
    views = ROOT / 'peaks'
    cohort_rows, fold_rows = publish(raw, result, views, src.stat().st_mtime, complete=True)
    files = {'index.html': (views / 'index.html').read_bytes()}
    check('3,000/3,000'.encode() in files['index.html'] and
          files['index.html'].count(b'<polyline ') == 50, 'Missing plots')
    for name, expected in [('cohorts', cohort_rows), ('folds', fold_rows), ('epochs', result['epochs'])]:
        file = views / (name + '.csv')
        content = file.read_bytes()
        table = list(csv.reader(io.StringIO(content.decode('utf-8-sig'))))
        check(table[1:] == [list(map(str, row)) for row in expected], 'Stale export')
        files[file.name] = content
    files['aggregate.json'] = raw
    files['checks.json'] = counts.read_bytes()
    files['stability.csv'] = current(ROOT / 'audit' / 'stability.csv').read_bytes()
    check(list(csv.reader(io.StringIO(files['stability.csv'].decode('utf-8-sig'))))[1:] ==
          result['stable'], 'Stale stability export')
    early = sum(row[3] <= 30 for row in fold_rows)
    macro = cohort_rows[-1]
    note = f"""# UNI2-h · W5 · DSS 十癌种五折验证

解压后在浏览器中打开 index.html。可以展开任一癌种，查看各折的 60 轮验证 C-index 与 NLL。也可以直接读取 cohorts.csv、folds.csv 和 epochs.csv。

本轮只运行完整 V1 的 W5 权重。使用 UNI2-h 原生五折、病理与 RNA、B32、每名患者每次最多 4096 个 patch。共 4,760 名患者，1,117 次 DSS 事件，每名患者恰好验证一次。每折自监督训练 60 轮，然后冻结各轮快照，分别在训练折内为 Four 选择参数并重拟合。

主表先在每折 E1–60 内取最高验证 C-index，再对该癌种五折和十个癌种逐层等权平均，得到 **{macro[2]}**。原始峰值相同时选取最早一轮。{early} 折的峰轮在 E1–30。E31–60 峰均值为 {macro[9]}，固定 E60 为 {macro[10]}，E56–60 均值为 {macro[11]}。全部基于未舍入值计算，展示时统一四舍五入至三位小数。

主表口径在前两个癌种已有结果后改为全程峰值。同一验证折参与选轮和报分，存在选择偏倚。本轮未评估独立测试集，不能单独判断 W5 相对其他权重的效果。历史 UNI 的特征、划分、批量和选峰窗口可能不同。

cohorts.csv 的标准差描述五个峰值的折间波动。stability.csv 的标准差描述各折末五轮均值的波动。两者都是样本标准差。checks.json 记录划分、RNA 内容和 100 个保存风险结果的独立核对计数。aggregate.json 为原始精度聚合曲线，每个 curve 按 E1–60 排列，每轮依次存放 C-index 和 NLL。

正式训练包 SHA256 为 `{PACKAGE}`。SHA256SUMS 提供本汇总包内各文件的校验值。
"""
    files['README.md'] = note.encode('utf-8')
    for payload in files.values():
        check(not any(key in payload for key in (b'TCGA-', b'patient_id', b'rna_npy', b'wsi_pt')),
              'Unapproved information')
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(payload).hexdigest()}  {name}\n'
                                  for name, payload in files.items()).encode('ascii')
    dest = ROOT / 'UNI2H_W5_DSS_10C5F_E60.zip'
    if not dest.exists():
        with ZipFile(dest, 'x', compression=ZIP_DEFLATED) as z:
            for name, payload in files.items():
                z.writestr(name, payload)
    with ZipFile(dest) as z:
        check(z.testzip() is None and sorted(z.namelist()) == sorted(files), 'Archive check')
        check(all(z.read(k) == v for k, v in files.items()), 'Archive contents')
    print(dest.name, 'OK', len(files), 'files', len(result['epochs']), 'epochs', 'macro', macro[2])


if __name__ == '__main__':
    pack()
