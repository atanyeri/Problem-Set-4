"""Three identification strategies behind one interface (ECON 5200 PS4).
Every estimator takes a data frame and column names and returns an estimate
with the same keys: estimate, se and n. recovers then tests any """
from __future__ import annotations
from typing import Sequence
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust

# your estimator for selection on observables
def adjust_effect(df: pd.DataFrame, outcome: str, treatment: str, covariates: Sequence[str] = ()) -> dict:
  '''OLS on the treatment and covariates. Valid if take-up is as good as random given the covariates
  targets the average effect
  '''
  fit = smf.ols(f'{outcome} ~ ' + ' + '.join([treatment, *covariates]), data=df).fit()
  return {'estimate': float(fit.params[treatment]), 'se': float(fit.bse[treatment]), 'n': int(fit.nobs)}

# your IV estimator (distance as the instrument)
def iv_effect(df: pd.DataFrame, outcome: str, treatment: str, instrument: str, covariates: Sequence[str] = ()) -> dict:
  '''2SLS with robust errors, covariates in both stages. Valid if instrument is relevant, random and excluded
  targets the complier effect (LATE)
  '''
  rhs = ' + '.join(['1', *covariates, f'[{treatment} ~ {instrument}]'])
  fit = IV2SLS.from_formula(f'{outcome} ~ {rhs}', data=df).fit(cov_type='robust')
  return {'estimate': float(fit.params[treatment]), 'se': float(fit.std_errors[treatment]), 'n': int(fit.nobs)}

# your fuzzy RD estimator (the eligibility cutoff)
def rd_effect(df: pd.DataFrame, outcome: str, treatment: str, running: str, cutoff: float, eligible_below: bool = True) -> dict:
  '''fuzzy RD recentered so eligible units are on the right. 
  Returns the bias-corrected estimate with its robust se. 
  n counts units inside the bandwidth. Valid only if eligibility changes at the cutoff
  targets compliers at the cutoff
  '''
  x = (cutoff - df[running]) if eligible_below else (df[running] - cutoff)
  fit = rdrobust(y=df[outcome], x=x, c=0, fuzzy=df[treatment])
  h = float(fit.bws.loc['h', 'left'])
  return {'estimate': float(fit.coef.loc['Robust'].iloc[0]),
          'se': float(fit.se.loc['Robust'].iloc[0]), 'n': int((x.abs() <= h).sum())}



if __name__ == "__main__":
  # each estimator asserted against its own target, on a world where its assumption holds
  near = lambda est, truth: abs(est['estimate'] - truth) <= 4 * est['se']
  for s in range(5):
    r = np.random.default_rng(s)

    # selection on observables holds: take-up depends on observed x1, x2
    x1, x2 = r.normal(0, 1, 5000), r.uniform(0, 10, 5000)
    d = (0.6 * x1 - 0.1 * (x2 - 5) + r.normal(0, 1, 5000) > 0).astype(int)
    eff = 1.5 + r.normal(0, 0.5, 5000)
    w = pd.DataFrame({'x1': x1, 'x2': x2, 'd': d, 'y': 10 + 2 * x1 + 0.5 * x2 + eff * d + r.normal(0, 2, 5000)})
    assert near(adjust_effect(w, 'y', 'd', ['x1', 'x2']), eff.mean()), f'adjust, seed {s}'

    # IV holds: hidden m confounds d, but z is random and excluded
    m, z = r.normal(0, 1, 5000), r.gamma(2.0, 8.0, 5000)
    d = (0.6 + 0.8 * m - 0.05 * z + r.normal(0, 1, 5000) > 0).astype(int)
    eff = 1.5 + 0.5 * m
    w = pd.DataFrame({'z': z, 'd': d, 'y': 20 + 3 * m + eff * d + r.normal(0, 3, 5000)})
    late = np.cov(z, eff * d)[0, 1] / np.cov(z, d)[0, 1]  # what 2SLS targets
    assert near(iv_effect(w, 'y', 'd', 'z'), late), f'IV, seed {s}'

    # RD holds: only eligibility (x below 25) changes at the cutoff
    m, x = r.normal(0, 1, 20000), r.uniform(5, 45, 20000)
    idx = -1.0 + 0.6 * m + r.normal(0, 1, 20000)
    d = (idx + 2.0 * (x < 25) > 0).astype(int)
    eff = 1.5 + 0.5 * m - 0.03 * (x - 25)
    w = pd.DataFrame({'x': x, 'd': d, 'y': 10 + 2 * m + 0.5 * x + eff * d + r.normal(0, 2, 20000)})
    compliers = (np.abs(x - 25) < 0.5) & (idx + 2.0 > 0) & (idx <= 0)
    assert near(rd_effect(w, 'y', 'd', 'x', 25.0), eff[compliers].mean()), f'RD, seed {s}'
