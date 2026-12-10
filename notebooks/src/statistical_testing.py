import statsmodels.stats.multitest as multi
import pandas as pd
import numpy as np
import pingouin as pg
from tqdm import tqdm

def perform_linear_regression(data, dep_vars, covariates):
    """
    Performs linear regression on a given dataset for multiple dependent variables.

    This function iterates over a list of dependent variables (dep_vars), performing linear regression against specified covariates for each. It handles missing data, calculates the residuals, and applies FDR correction to the p-values. It also determines the direction of the relationships.

    Parameters:
    data (pd.DataFrame): The dataset containing dependent variables and covariates.
    dep_vars (list): A list of column names in 'data' to be treated as dependent variables.
    covariates (list): A list of column names in 'data' to be used as covariates in the linear regression.

    Returns:
    tuple: A tuple containing two elements:
        - pd.DataFrame: A DataFrame with regression statistics for each dependent variable.
        - dict: A dictionary of residuals for each dependent variable.
    """

    stats, residuals = [], {}
    for dep_var in tqdm(dep_vars):
        df = data[[dep_var] + covariates].dropna()
        lm = pg.linear_regression(X=df[covariates], y=df[dep_var], relimp=True)
        residuals[dep_var] = pd.Series(lm.residuals_, index=df.index)
        lm = lm.assign(dep_var=dep_var, nr_obs=df.shape[0], df_model=lm.df_model_, df_residual=lm.df_resid_)
        stats.append(lm)

    stats = pd.concat(stats)
    reject, qvalue = multi.fdrcorrection(stats['pval'], alpha=0.05, method='indep')
    stats = stats.assign(qvalue=qvalue, rejected=reject)
    stats['-Log10 P-value'] = -np.log10(stats['pval'])
    stats['direction'] = np.where(stats['coef'] > 0, 'pos', 'neg')
    stats.loc[~stats['rejected'], 'direction'] = 'not significant'

    return stats, residuals