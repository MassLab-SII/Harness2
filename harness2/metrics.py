"""Model-level metrics over a harness x task score matrix (Harness Index, Mean, Worst, Best, SD, P10/P90)."""
import math


def percentile(values, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    v = sorted(values);pos = (len(v) - 1) * q;lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def harness_index(matrix):
    """HI = mean over tasks of 100 - RMS(100 - score) across harnesses; matrix[h][t] is a 0..1 score."""
    tasks = len(matrix[0]);per_task = []
    for t in range(tasks):
        deficits = [(100 - 100 * row[t]) ** 2 for row in matrix]
        per_task.append(100 - math.sqrt(sum(deficits) / len(deficits)))
    return sum(per_task) / len(per_task)


def summarize(matrix):
    """Metrics of the paper's Table 1 for one model; matrix[h][t] in 0..1, all rows equal length."""
    if not matrix or len({len(row) for row in matrix}) != 1 or not matrix[0]:
        raise ValueError('score matrix must be a non-empty rectangle (harnesses x tasks)')
    pooled = [s for row in matrix for s in row]
    configs = [100 * sum(row) / len(row) for row in matrix]
    mu = sum(configs) / len(configs)
    return {'mean': 100 * sum(pooled) / len(pooled), 'hi': harness_index(matrix),
            'worst': min(configs), 'best': max(configs),
            'sd': math.sqrt(sum((c - mu) ** 2 for c in configs) / len(configs)),
            'p10': percentile(configs, .1), 'p90': percentile(configs, .9),
            'harnesses': len(matrix), 'tasks': len(matrix[0])}


TABLE_KEYS = ('hi', 'mean', 'worst', 'best', 'sd', 'p10', 'p90')


def score_file_metrics(path):
    """Metrics per model from a score file {configs, tasks, models: [{id, label, scores[c][t]}]}, sorted by HI."""
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text());rows = []
    for model in data['models']:
        matrix = model['scores']
        if len(matrix) != len(data['configs']) or any(len(row) != len(data['tasks']) for row in matrix):
            raise ValueError('score matrix does not match configs x tasks: ' + model['id'])
        # Match the episode grader's score domain. The range check also rejects NaN and infinities.
        for h, row in enumerate(matrix):
            for t, score in enumerate(row):
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError(f"{model['id']}: scores[{h}][{t}] must be a number in [0, 1]")
        stats = summarize(matrix)
        rows.append({'model': model['label'], **{k: round(stats[k], 2) for k in TABLE_KEYS},
                     **{k: stats[k] for k in ('harnesses', 'tasks')}})
    return sorted(rows, key=lambda r: -r['hi'])


def markdown_table(rows):
    lines = ['| Model | HI | Mean | Worst | Best | SD | P10 | P90 |', '|---|' + '---:|' * len(TABLE_KEYS)]
    lines += ['| %s | %s |' % (r['model'], ' | '.join('%.2f' % r[k] for k in TABLE_KEYS)) for r in rows]
    return '\n'.join(lines)
