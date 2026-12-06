"""Evaluate and plot trajectory retrieval directly from the five benchmark CSVs.

Usage:
    python plot_benchmark_from_raw.py --input-dir . --output plots --budget 1000

Dependencies: pandas, numpy, matplotlib. No precomputed comparison CSV required.

Recall@10 = |retrieved IDs intersect exact top-10 IDs| / |ground-truth IDs|.
Quality = mean rank-aligned score ratio (ground-truth / retrieved for distances;
retrieved / ground-truth for similarities), with zero-safe handling.
Quality is descriptive and can exceed 1 for rank-aligned scores; do not interpret
it as a bounded recall measure. LCSS is treated as similarity (higher is better).

Timing fields are repeated on each returned neighbor row; one timing observation
per (query, budget, metric, method) is used, never the sum of neighbor rows.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FILES = {
    'Spatial-only': 'spatial_only_results.csv',
    'Vector-first': 'vector_only_results.csv',
    'Spatial-first hybrid': 'hybrid_results.csv',
    'HNSW-first hybrid': 'hybrid_vector_first_results.csv',
}
METHODS = list(FILES)
METRICS = ['lsed', 'dtw', 'edr', 'lcss', 'dfd']
CATEGORIES = ['High', 'Moderate', 'Low', 'Very Low']
COLORS = dict(zip(METHODS, plt.get_cmap('tab10').colors[:4]))
GT_REQUIRED = {'query_trip_id','category','metric','rank','neighbor_trip_id','score'}
RUN_REQUIRED = GT_REQUIRED | {'budget','retrieval_seconds','reranking_seconds','candidates_evaluated'}
KEYS = ['query_trip_id','category','metric']


def read_csv(path, required):
    df = pd.read_csv(path, dtype={'query_trip_id': 'int64', 'neighbor_trip_id': 'int64'})
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    if df.duplicated([*KEYS, *(['budget'] if 'budget' in df else []), 'rank']).any():
        raise ValueError(f'{path}: duplicate ranks within query/metric/budget')
    if df.duplicated([*KEYS, *(['budget'] if 'budget' in df else []), 'neighbor_trip_id']).any():
        raise ValueError(f'{path}: duplicate neighbor IDs within query/metric/budget')
    return df


def score_quality(gt, found, metric):
    """Rank-aligned score ratio, not a bounded [0,1] metric."""
    if not found:
        return 0.0
    gt_scores = np.asarray([v[1] for v in gt], dtype=float)
    found_scores = np.asarray([v[1] for v in found], dtype=float)
    n = min(len(gt_scores), len(found_scores))
    gt_scores, found_scores = gt_scores[:n], found_scores[:n]
    if metric == 'lcss':
        numerator, denominator = found_scores, gt_scores
    else:
        numerator, denominator = gt_scores, found_scores
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = np.divide(numerator, denominator,
                           out=np.full(n, np.nan), where=denominator != 0)
    # Identical zero scores are an exact match, not an undefined ratio.
    ratios[(numerator == 0) & (denominator == 0)] = 1.0
    finite = ratios[np.isfinite(ratios)]
    return float(finite.mean()) if len(finite) else np.nan


def evaluate(input_dir):
    gt = read_csv(input_dir / 'ground_truth_top10.csv', GT_REQUIRED)
    ground = {}
    for key, part in gt.groupby(KEYS, sort=False):
        part = part.sort_values('rank')
        ground[key] = list(zip(part.neighbor_trip_id.astype('int64'), part.score))
    if not ground:
        raise ValueError('Ground truth has no rows')
    query_meta = gt[['query_trip_id','category']].drop_duplicates()
    if query_meta.duplicated('query_trip_id').any():
        raise ValueError('A query has multiple categories in ground truth')

    output = []
    for method, filename in FILES.items():
        df = read_csv(input_dir / filename, RUN_REQUIRED)
        budgets = sorted(df.budget.unique().tolist())
        if not budgets:
            raise ValueError(f'{filename}: no budgets')
        groups = {key: p.sort_values('rank') for key, p in
                  df.groupby([*KEYS, 'budget'], sort=False)}
        unknown = set((q,c,m) for q,c,m,_ in groups) - set(ground)
        if unknown:
            raise ValueError(f'{filename}: result keys missing from ground truth: {list(unknown)[:3]}')
        for (qid, category, metric), exact in ground.items():
            for budget in budgets:
                part = groups.get((qid, category, metric, budget))
                if part is None:
                    # No output rows may mean zero candidates, or a failed/incomplete run.
                    # Never silently turn missing results into zero recall.
                    raise ValueError(
                        f'{filename}: missing query={qid}, category={category}, '
                        f'metric={metric}, budget={budget}. '
                        'Record empty-result benchmark rows or investigate missing runs.'
                    )
                for col in ['retrieval_seconds','reranking_seconds','candidates_evaluated']:
                    if part[col].nunique(dropna=False) != 1:
                        raise ValueError(f'{filename}: inconsistent {col} for query={qid}, budget={budget}, metric={metric}')
                found = list(zip(part.neighbor_trip_id.astype('int64'), part.score))
                gt_ids = {int(tid) for tid,_ in exact}
                recall = len(gt_ids & {int(tid) for tid,_ in found}) / len(gt_ids)
                retrieval = float(part.retrieval_seconds.iloc[0])
                reranking = float(part.reranking_seconds.iloc[0])
                candidates = int(part.candidates_evaluated.iloc[0])
                if candidates > budget:
                    raise ValueError(f'{filename}: actual candidates exceed budget {budget}')
                output.append(dict(method=method, query_trip_id=qid,
                    category=category, budget=int(budget), metric=metric,
                    recall=recall, quality=score_quality(exact, found, metric),
                    retrieval=retrieval, reranking=reranking,
                    end_to_end=retrieval+reranking,
                    candidates=candidates, returned=len(found)))
        print(f'{method}: {len(df):,} ranked rows; budgets {budgets}')
    return pd.DataFrame(output)


def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / f'{name}.png', dpi=200, bbox_inches='tight')
    fig.savefig(folder / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def plot_lines(data, x, y, xlabel, ylabel, title, folder, name, percent=False):
    fig, ax = plt.subplots(figsize=(8,5))
    for method in METHODS:
        p = data[data.method == method].sort_values(x)
        if len(p):
            ax.plot(p[x], p[y] * (100 if percent else 1), marker='o',
                    linewidth=2, color=COLORS[method], label=method)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    save(fig, folder, name)


def plots(df, out, budget):
    cols = ['recall','quality','retrieval','reranking','end_to_end','candidates']
    summary = df.groupby(['method','budget'],as_index=False)[cols].mean()
    by_metric = df.groupby(['method','budget','metric'],as_index=False)[cols].mean()
    by_category = df.groupby(['method','budget','category'],as_index=False)[cols].mean()
    summary.to_csv(out/'summary_by_budget.csv', index=False)
    by_metric.to_csv(out/'summary_by_metric.csv', index=False)
    by_category.to_csv(out/'summary_by_selectivity.csv', index=False)
    df.to_csv(out/'comparison_per_query.csv', index=False)

    plot_lines(summary,'budget','recall','Candidate budget','Mean Recall@10 (%)',
               'Recall@10 vs candidate budget',out,'recall_by_budget',True)
    plot_lines(summary,'budget','end_to_end','Candidate budget','Mean latency (seconds)',
               'End-to-end latency vs candidate budget',out,'latency_by_budget')
    plot_lines(summary,'budget','quality','Candidate budget','Mean rank-aligned score ratio',
               'Similarity quality vs candidate budget',out,'similarity_quality')
    plot_lines(summary,'budget','candidates','Candidate budget','Mean actual candidates',
               'Actual candidates vs requested budget',out,'candidates_by_budget')

    fig,ax=plt.subplots(figsize=(8,5))
    for method in METHODS:
        p=summary[summary.method==method].sort_values('budget')
        ax.plot(p.end_to_end,p.recall*100,marker='o',linewidth=2,
                label=method,color=COLORS[method])
        for r in p.itertuples():
            ax.annotate(str(r.budget),(r.end_to_end,r.recall*100),
                        xytext=(3,4),textcoords='offset points',fontsize=7)
    ax.set(xlabel='Mean end-to-end latency (seconds)',ylabel='Mean Recall@10 (%)',
           title='Recall–latency trade-off')
    ax.grid(alpha=.25);ax.legend(fontsize=9)
    save(fig,out,'recall_latency_tradeoff')

    width=.19
    sel=by_category[by_category.budget==budget]
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(CATEGORIES))
    for i,method in enumerate(METHODS):
        p=sel[sel.method==method].set_index('category').reindex(CATEGORIES)
        ax.bar(x+(i-1.5)*width,p.recall.to_numpy()*100,width,
               label=method,color=COLORS[method])
    ax.set_xticks(x,CATEGORIES)
    ax.set(ylabel='Mean Recall@10 (%)',title=f'Recall by query selectivity (budget {budget:,})')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.25)
    save(fig,out,'recall_by_selectivity')

    met=by_metric[by_metric.budget==budget]
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(METRICS))
    for i,method in enumerate(METHODS):
        p=met[met.method==method].set_index('metric').reindex(METRICS)
        ax.bar(x+(i-1.5)*width,p.recall.to_numpy()*100,width,
               label=method,color=COLORS[method])
    ax.set_xticks(x,[m.upper() for m in METRICS])
    ax.set(ylabel='Mean Recall@10 (%)',title=f'Recall by similarity metric (budget {budget:,})')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.25)
    save(fig,out,'recall_by_metric')

    p=summary[summary.budget==budget].set_index('method').reindex(METHODS)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(METHODS))
    ax.bar(x,p.retrieval,color='#4c78a8',label='Candidate retrieval')
    ax.bar(x,p.reranking,bottom=p.retrieval,color='#f58518',label='Exact reranking')
    ax.set_xticks(x,['Spatial-only','Vector-first','Spatial-first\nhybrid','HNSW-first\nhybrid'])
    ax.set(ylabel='Mean latency (seconds)',title=f'Latency breakdown (budget {budget:,})')
    ax.legend();ax.grid(axis='y',alpha=.25)
    save(fig,out,'latency_breakdown')


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('plots'))
    p.add_argument('--budget',type=int,default=1000)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    df=evaluate(args.input_dir)
    if args.budget not in df.budget.values:
        raise ValueError(f'Budget {args.budget} absent; available {sorted(df.budget.unique())}')
    plots(df,args.output,args.budget)
    print(f'Generated 8 PNG + 8 PDF plots and 4 CSVs in {args.output.resolve()}')
    print(f'Queries: {df.query_trip_id.nunique()}; budgets: {sorted(df.budget.unique())}')

if __name__=='__main__':
    main()
