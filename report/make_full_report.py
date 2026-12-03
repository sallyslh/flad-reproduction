# Builds report/FLAD_full_results.md (and .html for the PDF) from:
#   RESULTS.md (reproduction + pitfall tests, 5 seeds), results/csv_dup/* (per-seed vs paper),
#   ../flad-dishonest-clients/ATTACK_RESULTS.md (dishonest-client experiment)
# Run from the repository root:  python report/make_full_report.py
import os
import re
import datetime
import subprocess
import tempfile
import markdown
import pandas as pd

REPO = os.getcwd()
ATTACK = os.path.join(os.path.dirname(REPO), 'flad-dishonest-clients', 'ATTACK_RESULTS.md')
OUT = os.path.join(REPO, 'report')
NAMES = {'flad': 'FLAD', 'fedavg_e1': 'FedAvg E=1', 'fedavg_e5': 'FedAvg E=5'}


def shift(text, levels=1):
    # demote every Markdown heading, skipping fenced code blocks; drop the document title line
    out, code = [], False
    for line in text.splitlines():
        if line.startswith('```'):
            code = not code
        if not code and line.startswith('# '):
            continue
        if not code and line.startswith('#'):
            line = '#' * levels + line
        out.append(line)
    return '\n'.join(out)


def body_after_title(path):
    with open(path, encoding='utf-8') as fh:
        return shift(fh.read())


def md_table(rows):
    cols = list(rows[0].keys())
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        lines.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    return '\n'.join(lines)


def per_seed_vs_paper(tag):
    root = os.path.join(REPO, 'results', tag)
    t5 = pd.read_csv(os.path.join(root, 'paper_table5.csv')).set_index('Metric')
    t6 = pd.read_csv(os.path.join(root, 'paper_table6.csv')).set_index('Attack')
    out = []
    for c in ['flad', 'fedavg_e1', 'fedavg_e5']:
        rows = [{'Run': '**Paper**', 'Rounds': '**{:.0f}**'.format(t5.loc['FL Rounds', c + ' paper']),
                 'Validation F1': '**{:.4f}**'.format(t5.loc['F1 Score', c + ' paper']),
                 'Test TPR (average)': '**{:.4f}**'.format(t6.loc['Average', c + ' paper']),
                 'WebDDoS TPR': '**{:.4f}**'.format(t6.loc['WebDDoS', c + ' paper']),
                 'Syn TPR': '**{:.4f}**'.format(t6.loc['Syn', c + ' paper']),
                 'Test F1': 'not reported', 'Test FPR': 'not reported'}]
        vals = []
        for seed in range(5):
            path = os.path.join(root, c + '_seed' + str(seed), 'test-results.csv')
            if not os.path.isfile(path):
                continue
            t = pd.read_csv(path)
            avg = t[t['Client'] == 'AVERAGE'].iloc[0]
            web = t[t['Client'].str.endswith('WebDDoS')]['Recall(TPR)'].iloc[0]
            syn = t[t['Client'].str.endswith('Syn')]['Recall(TPR)'].iloc[0]
            v = [avg['Rounds'], avg['BestValF1'], avg['Recall(TPR)'], web, syn, avg['F1'], avg['FPR']]
            vals.append(v)
            rows.append({'Run': 'Seed ' + str(seed), 'Rounds': '{:.0f}'.format(v[0]),
                         'Validation F1': '{:.4f}'.format(v[1]), 'Test TPR (average)': '{:.4f}'.format(v[2]),
                         'WebDDoS TPR': '{:.4f}'.format(v[3]), 'Syn TPR': '{:.4f}'.format(v[4]),
                         'Test F1': '{:.4f}'.format(v[5]), 'Test FPR': '{:.4f}'.format(v[6])})
        m = pd.DataFrame(vals).mean()
        rows.append({'Run': '*Our mean*', 'Rounds': '{:.1f}'.format(m[0]), 'Validation F1': '{:.4f}'.format(m[1]),
                     'Test TPR (average)': '{:.4f}'.format(m[2]), 'WebDDoS TPR': '{:.4f}'.format(m[3]),
                     'Syn TPR': '{:.4f}'.format(m[4]), 'Test F1': '{:.4f}'.format(m[5]), 'Test FPR': '{:.4f}'.format(m[6])})
        out.append('#### ' + NAMES[c] + '\n\n' + md_table(rows) + '\n')
    return '\n'.join(out)


def main():
    parts = []
    parts.append('# FLAD reproduction: full results\n')
    parts.append('Reproduction of R. Doriguzzi-Corin, D. Siracusa, "FLAD: Adaptive Federated Learning for DDoS Attack '
                 'Detection", Computers & Security 137 (2024), on the CIC-DDoS2019 CSV files; pitfall tests; and an '
                 'extension experiment with a dishonest client. Compiled on ' + datetime.date.today().isoformat() + '.\n')
    parts.append('This document collects **all the measured values**. It contains measurements and the experimental '
                 'set-up only: the analysis, the pitfall judgements and the conclusions belong in the project report.\n')
    parts.append('**Contents**\n\n'
                 '1. Paper vs our runs, seed by seed (main experiment)\n'
                 '2. Reproduction and pitfall tests: all tables (set-up, clients, three experiments, P6, P4, P8, notes, commands)\n'
                 '3. Extension: dishonest client manipulating FLAD\'s client selection\n'
                 '4. Where the files are\n')
    parts.append('<div class="pb"></div>\n')
    parts.append('## Part 1. Paper vs our runs, seed by seed\n')
    parts.append('Main experiment: data with duplicates (the paper does not remove duplicates), all 80 features, '
                 '13 clients, seeds 0 to 4. Paper values in bold. "Validation F1" is the paper\'s Table 5 measure '
                 '(average over the clients\' validation sets); the TPR columns are the paper\'s Table 6 measure '
                 '(share of attacks detected on the test sets). The paper does not report test F1 or FPR.\n')
    parts.append(per_seed_vs_paper('csv_dup'))
    parts.append('<div class="pb"></div>\n')
    parts.append('## Part 2. Reproduction and pitfall tests: all tables\n')
    parts.append('Same content as `RESULTS.md` in the repository.\n')
    # RESULTS.md links its figures relative to the repository root; this file lives in report/
    parts.append(body_after_title(os.path.join(REPO, 'RESULTS.md')).replace('](figures/', '](../figures/'))
    parts.append('<div class="pb"></div>\n')
    parts.append('## Part 3. Extension: dishonest client\n')
    parts.append('Question tested: can a dishonest client exploit FLAD\'s adaptive client selection by always reporting '
                 'F1 = 0, and does a server-side defense stop it without hurting the honest clients? '
                 'Same content as `ATTACK_RESULTS.md` (branch `feature/dishonest-clients`).\n')
    parts.append(body_after_title(ATTACK))
    parts.append('## Part 4. Where the files are\n')
    parts.append('| What | Where |\n|---|---|\n'
                 '| Code, results and RESULTS.md (reproduction, pitfall tests, 5 seeds) | GitHub sallyslh/flad-reproduction, branch main |\n'
                 '| Per-run outputs (models, training logs, per-client test results) | `results/csv_dup`, `results/csv_dedup`, `results/csv_dup_drop`, `results/csv_dup_pitfalls` |\n'
                 '| Figures (regenerated by make_figures.py) | `figures/` |\n'
                 '| Dishonest-client experiment (code, runs, ATTACK_RESULTS.md) | GitHub sallyslh/flad-reproduction, branch `feature/dishonest-clients` |\n'
                 '| This document | `report/FLAD_full_results.md` and `.pdf` |\n')
    text = '\n'.join(parts)
    with open(os.path.join(OUT, 'FLAD_full_results.md'), 'w', encoding='utf-8') as fh:
        fh.write(text)

    html = markdown.markdown(text.replace('<div class="pb"></div>', '\n<div class="pb"></div>\n'),
                             extensions=['tables', 'fenced_code'])
    css = ('@page { size: A4 landscape; margin: 10mm; }'
           'body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; color: #222; line-height: 1.35; }'
           'h1 { font-size: 20pt; border-bottom: 2px solid #345; padding-bottom: 4px; }'
           'h2 { font-size: 15pt; color: #234; border-bottom: 1px solid #aab; margin-top: 18px; }'
           'h3 { font-size: 12.5pt; color: #234; margin-top: 16px; } h4 { font-size: 10.5pt; margin: 8px 0 2px; }'
           'table { border-collapse: collapse; margin: 4px 0 8px; font-size: 7.8pt; page-break-inside: auto; }'
           'tr { page-break-inside: avoid; } thead { display: table-header-group; }'
           'th, td { border: 1px solid #c8ccd4; padding: 1px 5px; text-align: left; vertical-align: top; }'
           'th { background: #e9edf3; } tr:nth-child(even) td { background: #f7f8fa; }'
           'code { font-family: Consolas, monospace; font-size: 8.5pt; background: #f1f2f4; padding: 0 2px; }'
           'pre { background: #f1f2f4; padding: 6px; font-size: 8pt; white-space: pre-wrap; }'
           'img { max-width: 100%; max-height: 165mm; page-break-inside: avoid; }'
           '.pb { page-break-after: always; }')
    html_path = os.path.join(OUT, 'FLAD_full_results.html')
    with open(html_path, 'w', encoding='utf-8') as fh:
        fh.write('<!DOCTYPE html><html><head><meta charset="utf-8"><title>FLAD reproduction: full results</title>'
                 '<style>' + css + '</style></head><body>' + html + '</body></html>')
    print('Saved report/FLAD_full_results.md and .html')

    # PDF: printed by Microsoft Edge in headless mode (Windows), if it is installed
    edge = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    if os.path.isfile(edge):
        pdf_path = os.path.join(OUT, 'FLAD_full_results.pdf')
        subprocess.run([edge, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        '--user-data-dir=' + os.path.join(tempfile.gettempdir(), 'edgepdf'),
                        '--print-to-pdf=' + pdf_path, 'file:///' + html_path.replace('\\', '/')],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        os.remove(html_path)
        print('Saved report/FLAD_full_results.pdf')


if __name__ == '__main__':
    main()
