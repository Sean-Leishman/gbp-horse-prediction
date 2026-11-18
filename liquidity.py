"""Is the edge thin-market noise in the morning price? A falsifiable prediction.

The whole signal is `q`, the morning WAP: the strategy bets when `p - q > 3%`.
If `q` is formed on very little money, then "the market is wrong" and "the market
is noisy" are the same observation, and the edge is an artefact of estimating `q`
badly rather than of knowing something.

That has a sharp, falsifiable implication: **the edge must be larger where
morning volume is lower.** If instead it is flat across volume, the signal
survives the explanation.

This is a DIAGNOSIS of where the signal comes from, not another test of whether
the strategy is profitable (D-007: ROI/MDE = 0.56 here; D-009: that question is
closed on these folds). It is still a look at the same three test years, so it
joins the family -- but it asks about the signal's provenance, not its size.

Note what this is NOT about: executability. Bets settle at BSP, whose pre-off
pool is deep (median ~£14,290 at 11+). Thin MORNING volume does not stop the
trade; it undermines the number the trade is decided on.

    PYTHONPATH=. python liquidity.py
"""
import pandas as pd
import torch

from benter_stage2 import morning_priced
from power import CACHE_DIR
from walkforward import FOLDS, THRESHOLD

RAW = '/home/seanleishman/Projects/rpscrape/data/region/gb/flat/{}.csv'
COLS = ['date', 'date_race_id', 'won', 'odds', 'morning_wap', 'is_test']


def vol_lookup(year):
    """(date, morning_wap, bsp) -> morning_vol. That triple is unique per run in
    practice; duplicates are dropped rather than guessed at."""
    r = pd.read_csv(RAW.format(year), low_memory=False,
                    usecols=['date', 'bsp', 'morning_wap', 'morning_vol'])
    for c in ('bsp', 'morning_wap', 'morning_vol'):
        r[c] = pd.to_numeric(r[c], errors='coerce')
    r = r.dropna(subset=['bsp', 'morning_wap', 'morning_vol'])
    r['k'] = (r.date.astype(str) + '|' + r.morning_wap.round(2).astype(str)
              + '|' + r.bsp.round(2).astype(str))
    return r.drop_duplicates('k', keep=False).set_index('k')['morning_vol']


def main():
    frames = []
    for year in FOLDS:
        d = pd.read_csv(f'data/preprocessing/folds/{year}.csv', usecols=COLS,
                        low_memory=False)
        test = morning_priced(d[d.is_test & (d.date <= f'{year}-12-31')])
        c = torch.load(CACHE_DIR / f'power_cache_{year}.pt')

        # Alignment is the whole basis of the join: the cache rows are this
        # frame's rows, in this order. Assert it rather than trust it.
        assert len(test) == len(c['odds']), f'{year}: {len(test)} vs {len(c["odds"])} rows'
        assert torch.allclose(torch.tensor(test['odds'].values, dtype=torch.float32),
                              c['odds'], atol=1e-3), f'{year}: odds misaligned'

        t = test[['date', 'odds', 'morning_wap']].copy()
        t['edge'] = c['edge'].numpy()
        t['pnl'] = c['pnl'].numpy()
        t['won'] = test['won'].values
        t['k'] = (t.date.astype(str) + '|' + t.morning_wap.round(2).astype(str)
                  + '|' + t.odds.round(2).astype(str))
        t['morning_vol'] = t['k'].map(vol_lookup(year))
        frames.append(t)
        print(f'fold {year}: {len(t)} test rows, '
              f'{t.morning_vol.notna().mean()*100:.1f}% matched to a morning volume',
              flush=True)

    a = pd.concat(frames)
    sel = a[(a.edge > THRESHOLD) & a.morning_vol.notna()].copy()
    print(f'\nselected bets with a volume match: {len(sel)}')
    print(f'morning volume behind the price we disagree with:')
    for lo, hi in ((1, 11), (11, 21), (21, 1e9)):
        m = sel[(sel.odds > lo) & (sel.odds <= hi)]
        lab = f'BSP {lo}-{hi:g}' if hi < 1e9 else f'BSP {lo}+'
        print(f'  {lab:>12} n={len(m):>5}  median GBP {m.morning_vol.median():>8,.0f}  '
              f'p25 {m.morning_vol.quantile(.25):>7,.0f}  p75 {m.morning_vol.quantile(.75):>8,.0f}')

    print(f'\nTHE PREDICTION: if the edge is q-noise, it shrinks as volume rises.')
    sel['vq'] = pd.qcut(sel.morning_vol, 4, labels=['Q1 thinnest', 'Q2', 'Q3', 'Q4 deepest'])
    print(f'{"quartile":>12} {"bets":>6} {"med vol":>9} {"strike":>8} {"1/BSP":>8} '
          f'{"edge":>8} {"+-1SE":>7} {"ROI":>9}')
    for lab, g in sel.groupby('vq', observed=True):
        k, act = len(g), g.won.mean()
        imp = (1.0 / g.odds).mean()    # unnormalised: exchange overround is ~0 (D-001)
        se = (act * (1 - act) / k) ** .5
        print(f'{str(lab):>12} {k:>6} {g.morning_vol.median():>9,.0f} {act:>8.4f} '
              f'{imp:>8.4f} {act - imp:>+8.4f} {se:>7.4f} {g.pnl.mean()*100:>+8.2f}%')
    print('\n  A falling edge from Q1 to Q4 supports the q-noise explanation.')
    print('  A flat edge across quartiles refutes it, and the signal survives.')

    # Confound, found on first reading and resolved rather than ignored: volume
    # and price are collinear (Q1 strikes at ~14%, Q4 at ~38%), so the quartiles
    # above are partly price strata, and the edge is already known to vary by
    # price band. Re-run the same test WITHIN a coarse price split, so volume is
    # the only thing moving.
    print('\nSAME TEST WITHIN A PRICE SPLIT, so volume is the only variable')
    for lo_o, hi_o, lab in ((1, 11, 'BSP 1-11'), (11, 1e9, 'BSP 11+')):
        band = sel[(sel.odds > lo_o) & (sel.odds <= hi_o)].copy()
        band['vq'] = pd.qcut(band.morning_vol, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        print(f'  {lab}  (n={len(band)})')
        for q, g in band.groupby('vq', observed=True):
            k, act = len(g), g.won.mean()
            imp = (1.0 / g.odds).mean()
            se = (act * (1 - act) / k) ** .5
            print(f'    {q:>4} med vol {g.morning_vol.median():>7,.0f}  '
                  f'strike {act:>7.4f}  1/BSP {imp:>7.4f}  '
                  f'edge {act - imp:>+7.4f} +-{se:.4f}  ROI {g.pnl.mean()*100:>+7.2f}%')


if __name__ == '__main__':
    main()
