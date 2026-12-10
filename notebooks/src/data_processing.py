import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn import preprocessing
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from pathlib import Path
from datetime import date
from typing import Union

def read_pg_matrix(path: Path) -> pd.DataFrame:
    """Read a DIA-NN protein group matrix."""
    return pd.read_csv(path, sep="\t")

def pre_processing_wide(data_wide, proteinID_col='Protein IDs', geneName_col='Gene names', ID_sep=';',
                        sampleID_prefix=None, sampleID_suffix=None):
    df=data_wide.copy()
    df['Lead Protein ID']=df[proteinID_col].str.split(ID_sep).str[0]
    df['Lead Gene name']=df[geneName_col].str.split(ID_sep).str[0]
    df['ProteinID_GeneName']=df['Lead Protein ID'].astype(str) + '_' + df['Lead Gene name'].astype(str)
    df=df.set_index('ProteinID_GeneName')
    ID_cols=[proteinID_col, geneName_col, 'Lead Protein ID', 'Lead Gene name']
    df_IDs=df[ID_cols]
    df_data=df.drop(ID_cols, axis=1)

    sample_ids=df_data.columns
    if sampleID_prefix!=None:
        new_sample_ids=sample_ids.str.split(sampleID_prefix).str[1]
    else:
        new_sample_ids = sample_ids
    if sampleID_suffix!=None:
        new_sample_ids=new_sample_ids.str.split(sampleID_suffix).str[0]
    else:
        pass
    
    df_data.rename(dict(zip(sample_ids, new_sample_ids)), axis=1, inplace=True)
        
    df_data=df_data[new_sample_ids]
    
    return (df_IDs, df_data)

def calculate_data_completeness(dataframe, group_dict=None):
    """
    Calculate the completeness of data in a DataFrame, optionally per group.
    
    This function computes the completeness of data by determining the number of non-missing
    values for each protein in the given DataFrame. It returns a DataFrame with the 
    number of present data points, the percentage completeness, and the rank of each protein.
    When group_dict is provided, it calculates completeness for each group and stacks them
    with a 'Group' column for categorization.

    Args:
        dataframe (DataFrame): A wide-format DataFrame where rows represent proteins and columns represent samples.
        group_dict (dict, optional): A dictionary mapping column names to group names.
                                     Example: {'Sample1': 'GroupA', 'Sample2': 'GroupA', 
                                              'Sample3': 'GroupB', 'Sample4': 'GroupB'}
                                     If None, only overall completeness is calculated.

    Returns:
        DataFrame: A DataFrame with columns: 'Nr.PGs', '%Complete', 'rank', and 'Group'.
                  'Group' column will contain 'overall' for overall completeness, and group
                  names for group-specific completeness.

    Note:
        The input DataFrame should be in a wide format, with proteins as rows and samples as columns.
    """
    df = dataframe.copy()
    nr_proteins = df.shape[0]
    nr_samples = df.shape[1]
    
    # List to store all completeness dataframes
    all_results = []
    
    # Overall completeness
    df_overall = pd.DataFrame(df.count(axis=1), columns=['Nr.PGs']).sort_values(by='Nr.PGs', ascending=False)
    df_overall['%Complete'] = df_overall['Nr.PGs'] / nr_samples
    df_overall['rank'] = np.arange(nr_proteins)
    df_overall['Group'] = 'overall'
    all_results.append(df_overall)
    
    # Group-wise completeness if group_dict provided
    if group_dict:
        # Organize columns by group
        groups = {}
        for col_name, group_name in group_dict.items():
            if col_name not in df.columns:
                print(f"Warning: Column '{col_name}' not found in dataframe. Skipping.")
                continue
            
            if group_name not in groups:
                groups[group_name] = []
            groups[group_name].append(col_name)
        
        # Calculate completeness for each group
        for group_name, group_cols in groups.items():
            group_df = df[group_cols]
            nr_samples_group = len(group_cols)
            
            df_group = pd.DataFrame(group_df.count(axis=1), columns=['Nr.PGs']).sort_values(by='Nr.PGs', ascending=False)
            df_group['%Complete'] = df_group['Nr.PGs'] / nr_samples_group
            df_group['rank'] = np.arange(nr_proteins)
            df_group['Group'] = group_name
            all_results.append(df_group)
    
    # Combine all results into a single dataframe
    final_df = pd.concat(all_results, ignore_index=True)
    
    return final_df