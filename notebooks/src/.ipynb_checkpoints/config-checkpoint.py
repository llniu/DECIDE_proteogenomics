import pandas as pd
import numpy as np

def intersection(lst1, lst2):
    lst3 = list(set(lst1) & set(lst2))
    return lst3

def lookup(data, column, value):
    # Check if the value is a list or a numpy ndarray
    if isinstance(value, (list, np.ndarray)):
        df = data[data[column].isin(value)]
    else:
        # This handles both boolean and single value comparisons directly
        df = data[data[column] == value]
    return df
