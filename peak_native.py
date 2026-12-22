"""Peak-first report of the verified native W5 development curves. Local use only."""
import csv
import html
import io
import json
from datetime import datetime
from decimal import Decimal
from native_local_io import publish_local as atomic


def table(header, rows, highlight):
    def row(values, tag):
        cells = []
        for i, value in enumerate(values):
            attr = ' class="accent"' if i in highlight else ''
            cells.append(f'<{tag}{attr}>' + html.escape(str(value)) + f'</{tag}>')
        return '<tr>' + ''.join(cells) + '</tr>'
    return ('<div class="scroll"><table><thead>' + row(header, 'th') + '</thead><tbody>'
            + ''.join(row(v, 'td') for v in rows) + '</tbody></table></div>')


def trajectories(cancer, rows, selected, limits, fmt):
    """Show the same 60 raw points used for selection, with shared vertical limits."""
    palette = ['#006d63', '#315eb4', '#a84d0d', '#7748af', '#b03568']
    low, high = limits
    def xpos(e):
        return 68 + 896 * (e - 1) / 59
    def ypos(score):
        return 260 - 228 * (float(score) * 10 - low) / (high - low)
    svg = [f'<svg viewBox="0 0 1000 304" role="img" aria-label="{cancer} 各折 E1–60 验证 C-index 曲线">',
           '<text x="16" y="17">C-index</text>']
    for tick in range(low, high + 1):
        mark = Decimal(tick) / 10
        y = ypos(mark)
        stroke = '#90a0b2' if tick == 5 else '#e1e8ee'
        svg.append(f'<path d="M68 {y:.2f}H964" stroke="{stroke}"/>'
                   f'<text x="57" y="{y+5:.2f}" text-anchor="end">{fmt(mark)}</text>')
    for ep in (1, 10, 20, 30, 40, 50, 60):
        x = xpos(ep)
        svg.append(f'<path d="M{x:.2f} 32V260" stroke="#e9eef3"/>'
                   f'<text x="{x:.2f}" y="286" text-anchor="middle">E{ep}</text>')
    x = (xpos(30) + xpos(31)) / 2
    svg.append(f'<path d="M{x:.2f} 25V260" stroke="#6f8194" stroke-dasharray="5 5"/>')
    legend = []
    best = {row[1]: row[3] for row in selected}
    for record in rows:
        k = record['k']
        color = palette[k]
        seq = record['curve']
        peak = best[k]
        ci, nll = seq[peak - 1]
        legend.append(f'<span style="color:{color}"><b>● Fold {k}</b>　{fmt(ci)} · E{peak}</span>')
        coords = ' '.join(f'{xpos(e):.2f},{ypos(p[0]):.2f}' for e,p in enumerate(seq, 1))
        svg.append(f'<g class="series" tabindex="0" data-fold="{k}">'
                   f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2.3" stroke-linejoin="round"/>'
                   f'<circle cx="{xpos(peak):.2f}" cy="{ypos(ci):.2f}" r="5.4" fill="{color}" stroke="white" stroke-width="2">'
                   f'<title>Fold {k} · E{peak} · C {fmt(ci)} · NLL {fmt(nll)}</title></circle></g>')
    svg.append('</svg>')
    labels = '<th>轮次</th>' + ''.join(f'<th>Fold {r["k"]} · C</th><th>NLL</th>' for r in rows)
    data_rows = []
    for e in range(1, 61):
        cells = []
        for r in rows:
            ci, nll = r['curve'][e-1]
            cls = ' class="accent"' if e == best[r['k']] else ''
            cells.append(f'<td{cls}>{fmt(ci)}</td><td{cls}>{fmt(nll)}</td>')
        data_rows.append(f'<tr><td>E{e}</td>' + ''.join(cells) + '</tr>')
    return (f'<details class="curve" id="curve-{cancer}"><summary>展开 {cancer} 的 E1–60 曲线和逐轮分数</summary>'
            '<div class="legend">' + ''.join(legend) + '</div>'
            '<div class="scroll">' + ''.join(svg) + '</div>'
            '<small>圆点为各折最高分，竖虚线分隔 E1–30 和 E31–60。表内高亮单元格为选中轮次的 C 和 NLL。</small>'
            '<div class="scroll step-table"><table><thead><tr>' + labels + '</tr></thead><tbody>'
            + ''.join(data_rows) + '</tbody></table></div></details>')


def publish(raw, verified, folder, stamp, complete=False):
    from audit_native_progress import ORDER, check, average, fmt
    data = json.loads(raw, parse_float=Decimal)
    n = len(verified['folds'])
    folder.mkdir(exist_ok=True, parents=True)
    summaries, folds, macro = [], [], []
    detail = []
    from decimal import ROUND_FLOOR, ROUND_CEILING
    ticks = [Decimal(5), *(Decimal(10) * point[0] for r in data['rows'] for point in r['curve'])]
    limits = (max(0, min(4, int(min(ticks).to_integral_value(rounding=ROUND_FLOOR)))),
              min(10, max(6, int(max(ticks).to_integral_value(rounding=ROUND_CEILING)))))
    summary_head = ['癌种', '已验收', '五折峰均值', '折间标准差', *(f'Fold {k}' for k in range(5)),
                    'E31–60 峰均值', '固定 E60', '末五轮均值', '患者', '事件']
    fold_head = ['癌种', '折', '最高验证 C', '峰轮', '峰轮 NLL', 'E31–60 峰', '固定 E60', '末五轮均值',
                 '训练', '验证', '验证事件']
    epoch_head = ['癌种', '折', '轮', '验证 C', '验证 NLL']
    for i, c in enumerate(ORDER):
        rows = sorted((r for r in data['rows'] if r['c'] == c), key=lambda r: r['k'])
        cols = verified['cohorts'][i]
        values = []
        peaks = ['—'] * 5
        current = []
        for r in rows:
            k = r['k']
            seq = [point[0] for point in r['curve']]
            best = max(range(60), key=seq.__getitem__)
            peak = seq[best]
            late = max(seq[30:])
            end = average(seq[55:])
            check(peak >= late >= seq[-1] and peak >= end, 'Peak inequality')
            peaks[k] = fmt(peak)
            group = (peak, late, seq[-1], end)
            values.append(group)
            tr, va, _, ev = r['counts']
            row = [c.upper(), k, fmt(peak), best + 1, fmt(r['curve'][best][1]),
                   fmt(late), fmt(seq[-1]), fmt(end), tr, va, ev]
            ref = verified['folds'][len(folds)]
            check([str(row[j]) for j in (0, 1, 2, 3, 5, 6, 7)] ==
                  [ref[j] for j in (0, 1, 8, 10, 7, 6, 5)], 'Peak/fold audit mismatch')
            folds.append(row)
            current.append(row)
        score, sd, late, last, tail = ['—'] * 5
        if len(rows) == 5:
            metrics = [average(col) for col in zip(*values)]
            score, late, last, tail = map(fmt, metrics)
            check([score, late, last, tail] == [cols[j] for j in (7, 6, 5, 4)], 'Peak/cohort audit mismatch')
            sd = fmt((sum((x[0] - metrics[0]) ** 2 for x in values) / 4).sqrt())
            macro.append(metrics)
        summaries.append([c.upper(), cols[1], score, sd, *peaks, late, last, tail, cols[2], cols[3]])
        if rows:
            detail.append(f'<details open id="fold-{c}"><summary>{c.upper()}　{len(rows)}/5 折</summary>'
                          + table(fold_head, current, {2, 3})
                          + trajectories(c.upper(), rows, current, limits, fmt) + '</details>')
    if len(macro) == 10:
        score, late, last, tail = map(fmt, (average(col) for col in zip(*macro)))
        check(score == verified['cohorts'][-1][7], 'Macro mismatch')
        summaries.append(['十癌种等权', '50/50', score, '—', *['—']*5, late, last, tail, 4760, 1117])
    for name, header, rows in [('cohorts', summary_head, summaries), ('folds', fold_head, folds),
                               ('epochs', epoch_head, verified['epochs'])]:
        buf = io.StringIO(newline='')
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerows(rows)
        atomic(folder / (name + '.csv'), buf.getvalue().encode('utf-8-sig'))
    now = datetime.fromtimestamp(stamp).astimezone().strftime('%Y-%m-%d %H:%M %z')
    active = verified['active']
    if complete:
        state = '调度正常结束，模型文件与成绩已复核。'
    elif active:
        state = (f"正在进行 {active['c'].upper()} Fold {active['k']}，"
                 f"训练 {active['ssl']}/60 轮，已评分 {len(active['val'])}/60 轮。")
    elif n == 50:
        state = '已收齐 50 折，等待最终文件复核。'
    else:
        state = '当前快照未记录正在评分或训练的折。'
    jumps = ''.join(f'<a href="#fold-{c}">{c.upper()}</a>' for c in ORDER if any(r['c']==c for r in data['rows']))
    body = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>W5 · DSS 五折峰值</title>
<style>body{{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f3f6fa;color:#17324b;margin:0 auto;padding:20px;max-width:1450px}}
header{{padding:20px 28px;color:#fff;background:#102f48;border-radius:12px}}h1{{font-size:25px;margin:6px 0}}
h2{{font-size:20px}}.scroll{{overflow:auto;background:white;border-radius:9px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{white-space:nowrap;text-align:right;padding:10px 12px;border-bottom:1px solid #e5edf1}}
th{{font-size:13px;background:#e5edf1;color:#17324b}}td:first-child,th:first-child{{text-align:left;font-weight:bold;position:sticky;left:0;background:#f9fbfd}}
.accent{{color:#005d50;background:#d9f4ee;font-weight:700}}tbody tr:hover td{{background:#e7f6fd}}
a{{color:#006554;font-weight:600}}nav{{padding:14px 0;display:flex;gap:24px;flex-wrap:wrap}}
.curve{{background:#fff;padding:0 12px 10px;border-radius:0 0 10px 10px}}.curve summary{{color:#006554;font-size:14px}}
.legend{{display:flex;gap:8px 24px;flex-wrap:wrap;padding:8px}}svg{{display:block;width:100%;min-width:680px;max-width:1300px;margin:auto}}
svg text{{font:14px system-ui;fill:#40556b}}svg:has(.series:is(:hover,:focus)) .series:not(:hover,:focus){{opacity:.18}}
.step-table{{max-height:445px;margin-top:12px}}.step-table thead{{position:sticky;top:0;z-index:2}}
.step-table td,.step-table th{{padding:6px 12px}}.step-table td:nth-child(even){{border-left:1px solid #e5edf1}}
.step-table .accent{{box-shadow:inset 0 -2px #007866}}details[id^="fold-"]{{margin-bottom:16px;scroll-margin-top:12px}}
summary{{font-size:16px;cursor:pointer;font-weight:bold;padding:12px 4px}}p{{max-width:100ch}}small{{font-size:13px}}</style></head>
<body><header><small>HistoOmics-MI-Surv　/　UNI2-h　/　W5　/　B32　/　4096 patches</small>
<h1>DSS 五折验证 · 每折最高 C-index</h1>
<div>已验收 {n}/50 折　·　{60*n:,}/3,000 个评分点　·　{len(macro)}/10 个癌种完成五折</div>
<div>{state}</div><small>数据同步时间 {now}</small></header>
<nav><a href="cohorts.csv">下载癌种汇总</a><a href="folds.csv">下载各折峰值和峰轮</a>
<a href="epochs.csv">下载每一轮 C 与 NLL</a><a href="#fold">查看各折明细</a></nav>
<p>每折从第 1–60 轮取最高验证 C-index，五折等权平均。五折齐全后显示均值和折间样本标准差。
患者与事件列为该癌种的计划总数。Fold 0–4 各列均为该折最高分。</p>
{table(summary_head, summaries, {2})}
<p>同一验证折用于选轮和报分，结果可能偏高。此表用于探索，未使用独立测试集。
末五轮均值为 E56–60。与旧 UNI 队列比较时需另核对划分、特征和选峰窗口。</p>
<h2 id="fold">每折的最高分与峰轮</h2>
<nav aria-label="跳至对应癌种">{jumps}</nav>
<p>按原始值选峰和求均值，最后四舍五入至三位小数。原始峰值相同时取最早轮次。峰轮 NLL 为该轮的值。</p>
{''.join(detail)}</body></html>"""
    atomic(folder / 'index.html', body.encode('utf8'))
    return summaries, folds
