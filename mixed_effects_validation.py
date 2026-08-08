#!/usr/bin/env python3
"""
mixed_effects_validation.py
===========================
Fits the repeated-measures model requested by reviewers:

    lbl_acc ~ Method + Scan + Shift + (1 | BarcodeID)

Each barcode is measured 96 times (8 methods x 3 scans x 4 shift levels), so the
observations are not independent. This script quantifies the between-barcode
clustering and re-estimates the method effects accounting for it, to confirm the
ANCOVA / paired-test conclusions are unchanged.

WHAT IT REPORTS
---------------
1. Empirical ICC by variance decomposition (robust, always computable).
2. Mixed-effects fixed effects with barcode random intercepts (statsmodels).
3. Side-by-side comparison against the fixed-effects-only ANCOVA.

NUMERICAL NOTE (important)
--------------------------
statsmodels' MixedLM is unstable at this scale: with ~10,000 groups x 96
observations the random-effect variance intermittently collapses to the boundary
(Group Var = 0) depending on the subsample and seed, even though a direct
variance decomposition shows substantial between-barcode variance. The FIXED
effects are unaffected -- they reproduce the ANCOVA estimates to within ~0.05 pp
in every run. The script therefore reports the empirical ICC separately as the
trustworthy clustering estimate, and runs several subsample seeds so the
stability of the fixed effects is visible rather than assumed.

USAGE
-----
    pip install pyarrow pandas numpy statsmodels
    python mixed_effects_validation.py
    # optional: --parquet path/to/full_results_combined.parquet
    # optional: --n-barcodes 4000 --seeds 1 2 3   (subsampling for the MixedLM fit)
"""

import argparse, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# NOTE: the raw parquet stores the method column under its original internal
# label; this mapping normalizes it to the public name without touching the
# underlying data file.
METHOD_MAP = {'Proposed_v48_unsupervised': 'acePC', 'Standard': 'No Enhancement',
              'GrayWorld': 'Gray-world'}
ORDER = ['acePC', 'GHE_PC', 'Gray-world', 'GHE_y', 'No Enhancement',
         'UniformHSV', 'CLAHE', 'Gamma']


def load(path):
    df = pd.read_parquet(path)
    df['method'] = df['method'].astype(str).map(lambda x: METHOD_MAP.get(x, x))
    df = df.dropna(subset=['lbl_acc']).copy()
    df['shift_val'] = df['shift'].astype(str).str.extract(r'(\d+)').astype(float)
    df['method'] = pd.Categorical(df['method'], categories=ORDER)
    return df


def empirical_icc(df):
    """One-way random-effects ICC by variance decomposition (no optimizer)."""
    g = df.groupby('barcode_id')['lbl_acc']
    means = g.mean()
    grand = df['lbl_acc'].mean()
    k = df['barcode_id'].nunique()
    N = len(df)
    n_per = N / k
    ssb = float((g.size() * (means - grand) ** 2).sum())
    ssw = float(((df['lbl_acc'] - df['barcode_id'].map(means)) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    icc = (msb - msw) / (msb + (n_per - 1) * msw)
    return icc, float(means.var()), msw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet', default='full_results_combined.parquet')
    ap.add_argument('--n-barcodes', type=int, default=4000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--out', default='mixed_effects_results.csv')
    args = ap.parse_args()

    df = load(args.parquet)
    print(f'{len(df):,} observations | {df["barcode_id"].nunique():,} barcodes '
          f'| {len(df)/df["barcode_id"].nunique():.0f} obs per barcode\n')

    # ---- 1. empirical ICC -----------------------------------------------
    icc, var_between, msw = empirical_icc(df)
    print('=' * 68)
    print('  1. BETWEEN-BARCODE CLUSTERING (variance decomposition)')
    print('=' * 68)
    print(f'  Variance of per-barcode mean accuracy : {var_between:.3f}')
    print(f'  Mean within-barcode variance          : {msw:.3f}')
    print(f'  Empirical ICC                         : {icc:.4f}')
    print(f'\n  => barcode identity explains ~{100*icc:.1f}% of accuracy variance;')
    print('     the repeated-measures structure is real and worth modelling.\n')

    # ---- 2. mixed-effects fits ------------------------------------------
    import statsmodels.formula.api as smf
    print('=' * 68)
    print(f'  2. MIXED-EFFECTS  lbl_acc ~ method + scan + shift + (1|barcode)')
    print(f'     ({args.n_barcodes:,} sampled barcodes per fit, {len(args.seeds)} seeds)')
    print('=' * 68)

    ids_all = df['barcode_id'].unique()
    rows = []
    for seed in args.seeds:
        ids = np.random.default_rng(seed).choice(ids_all, args.n_barcodes, replace=False)
        sub = df[df['barcode_id'].isin(ids)]
        res = smf.mixedlm('lbl_acc ~ C(method) + scan + shift_val', sub,
                          groups=sub['barcode_id']).fit(method='lbfgs', maxiter=300)
        gv = float(res.cov_re.iloc[0, 0])
        print(f'  seed {seed}: n={len(sub):,}  GroupVar={gv:8.3f}  '
              f'Resid={res.scale:7.2f}  converged={res.converged}')
        for k in res.params.index:
            if k.startswith('C(method)') or k in ('scan', 'shift_val'):
                name = k.split('T.')[1].rstrip(']') if 'T.' in k else k
                rows.append({'seed': seed, 'term': name, 'coef': res.params[k],
                             'se': res.bse[k], 'z': res.tvalues[k], 'p': res.pvalues[k]})

    r = pd.DataFrame(rows)
    agg = r.groupby('term').agg(coef=('coef', 'mean'), coef_sd=('coef', 'std'),
                                se=('se', 'mean'), z=('z', 'mean'),
                                p=('p', 'max')).reindex(
        [m for m in ORDER if m != 'acePC'] + ['scan', 'shift_val'])

    print(f'\n  {"term":<18}{"coef (pp)":>11}{"sd(seeds)":>11}{"SE":>8}{"z":>10}{"p":>10}')
    print('  ' + '-' * 66)
    for term, row in agg.iterrows():
        print(f'  {term:<18}{row["coef"]:>11.3f}{row["coef_sd"]:>11.4f}'
              f'{row["se"]:>8.3f}{row["z"]:>10.1f}{row["p"]:>10.1e}')

    r.to_csv(args.out, index=False)
    print(f'\n  wrote {args.out}')

    # ---- 3. comparison vs ANCOVA ----------------------------------------
    print('\n' + '=' * 68)
    print('  3. AGREEMENT WITH THE FIXED-EFFECTS ANCOVA')
    print('=' * 68)
    import statsmodels.api as sm
    ols = smf.ols('lbl_acc ~ C(method) + scan + shift_val', data=df).fit()
    print(f'  {"term":<18}{"mixed":>10}{"ANCOVA":>10}{"diff":>9}')
    print('  ' + '-' * 47)
    for term, row in agg.iterrows():
        key = f'C(method)[T.{term}]' if term in ORDER else term
        if key in ols.params.index:
            d = row['coef'] - ols.params[key]
            print(f'  {term:<18}{row["coef"]:>10.3f}{ols.params[key]:>10.3f}{d:>+9.3f}')
    print('\n  => If the differences are small (<0.1 pp), accounting for barcode')
    print('     random effects does not change any conclusion, and the ANCOVA /')
    print('     paired-test results reported in the paper stand.')


if __name__ == '__main__':
    main()