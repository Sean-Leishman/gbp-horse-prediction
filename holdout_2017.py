"""PRE-REGISTERED second out-of-time holdout. Written 2026-12-20, BEFORE any 2017
race was scraped. The protocol is holdout.py's, unchanged, moved one year on:

  * holdout   = 2017-01-01..2017-12-31; train = everything before it (2016 included).
  * seeds 0/1/2 as one portfolio, decide on morning_wap, settle at BSP, 5% commission,
    threshold FIXED AT 3%, bootstrap over races.
  * BAR       = portfolio ROI positive with a 95% CI excluding zero. Nothing else passes.
  * POWER     = 2016's interval was about +/-9pp wide, so this bar is cleared only above
                roughly +8%. A fail below that is "not demonstrated", not "refuted" (D-012).

Run once, on the finished year. holdout.py's guard refuses a year that stops before December.

    python holdout_2017.py
"""
import holdout

holdout.HOLDOUT_START = '2017-01-01'
holdout.HOLDOUT_END = '2017-12-31'

if __name__ == '__main__':
    holdout.main()
