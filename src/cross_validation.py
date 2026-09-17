'''
Cross_validation_utils.py

Author: Philipp Ertz, pertz@uni-bonn.de
Created: 2026-05-13
Project: Coming Decade, Ex2Use

Functions for performing the cross-validation for the SpatBQR experiments.
'''

__author__ = "Philipp Ertz"
__version__ = "1.0.1"
__all__ = [
    "prepare_cv",
    "get_valid_cv_iterations",
]

import numpy as np
import pandas as pd
import inspect

#--------------------------------------------------------------------
# Cross-validation functions
#--------------------------------------------------------------------

def get_cv_idx_petal(iter:int, data:pd.DataFrame, block_length:int):

    init = data["start_year"]
    init0 = init.min()
    init_shift = init - init0
    nstart = len(np.unique(init.values))
    
    # Removed indices (zyclic)
    years = np.arange(1, nstart + 1)
    exclude = (np.arange(iter, iter + block_length)) % nstart
    mask = np.ones(nstart, dtype=bool)
    mask[exclude] = False
    i_year = years[mask]

    # select data for calibration
    i_cal = np.where((init_shift.isin(set(i_year))))[0] # for training

    # select data for verification
    i_ver = np.where((init_shift)==iter+1)[0]
    
    return((data.loc[i_cal], data.loc[i_ver]))

def get_cv_idx_oos(iter:int, data:pd.DataFrame, training_period:str):

    init = data["start_year"]
    init0 = init.min()
    init_shift = init - init0
    
    # parse training period
    try:
        ytrain_start, ytrain_end = training_period.split(":")
    except:
        raise Exception("Parameter training_period requires a string of the form '1961:1990'")

    ntrain = int(ytrain_end) - int(ytrain_start) + 1
    if iter< ntrain:
        #print(f"Iteration {iter} in training period, return None-type object")
        return(None,None)

    # select index based on observed year (training data) and on sy_start (verification)
    i_cal = np.where(data["obs_year"]<(iter+init0))[0]
    i_ver = np.where(init==(iter+1))[0]

    return((data.loc[i_cal], data.loc[i_ver]))
    

def get_cv_idx_ferro(iter:int, data:pd.DataFrame, block_length:int):

    init = data["start_year"]
    init0 = init.min()
    init_shift = init - init0

    # return None for iter < block_length
    if iter < block_length:
        return(None,None)

    # select index based on observed year (training data) and on sy_start (verificatoin)
    i_cal = np.where((data["obs_year"]<=(iter+init0))&(data["obs_year"]>=(iter+init0-block_length+1)))[0]
    i_ver = np.where(init_shift==(iter))[0]

    return((data.loc[i_cal], data.loc[i_ver]))
    

def get_cv_idx_bayes(iter:int, data:pd.DataFrame, block_length:int):

    init = data["start_year"]
    init0 = init.min()
    init_shift = init - init0

    # return None for iter < block_length
    if iter < block_length:
        return(None,None)

    # return long training window for iter == block_length
    if iter == block_length:
        # select index based on observed year (training data) and on sy_start (verification)
        i_cal = np.where((data["obs_year"]<=(iter+init0))&(data["obs_year"]>=(iter+init0-block_length+1)))[0]
        i_ver = np.where(init_shift==(iter+1))[0]

    # return only last 2 years for iter > block_length
    if iter > block_length:
        # select index based on observed year (training data) and on sy_start (verification)
        i_cal = np.where((data["obs_year"]<=(iter+init0)) & (data["obs_year"]>=(iter+init0-1)))[0] # last 2 years
        i_ver = np.where(init_shift==(iter+1))[0]

    return((data.loc[i_cal], data.loc[i_ver]))
    
       
def get_cv_idx_hbayes(iter:int, data:pd.DataFrame, block_length:int, thin_by:int=5):

    init = data["start_year"]
    init0 = init.min()
    init_shift = init - init0
        
    # return None for iter < block_length
    if iter < block_length:
        return(None,None)

    # select index based on observed year (training data) and on sy_start (verification)
    i_cal = np.where((data["obs_year"]<=(iter+init0))&(data["obs_year"]>=(iter+init0-block_length+1)))[0]
    i_ver = np.where(init_shift==(iter+1))[0]

    # return only last added year for iter > block_length full and the rest thinned
    thin_by = 5
    if iter > block_length:
        # thin first 9 years of i_cal
        i_old = list(np.where((data["obs_year"]<=(iter+init0-1))&(data["obs_year"]>=(iter+init0-block_length+1)))[0])
        i_new = list(np.where(data["obs_year"]==(iter+init0))[0])
        i_cal = np.array(i_old[::thin_by] + i_new)
    
    return((data.loc[i_cal], data.loc[i_ver]))
    

def prepare_cv(data: pd.DataFrame, iter: int, method: str, **kwargs) -> (pd.DataFrame,pd.DataFrame):
    '''
    Splits data set (data) in training and verification data set.
    Three methods are currently available: Pasternack et al. ("petal"), 
    Out-of-sample ("oos") and single split ("single_split").
    The function only performs one split depending on the iteration iter.

    ----------------------------
    Input data:
    data: pandas.DataFrame; with the following columns: 
            predictor variables, lead_year, start_year, obs_year, standardized start year t, 
            lead-time polynomials, observations y
    iter: int; number of current iteration; starts at 0 (python convention)

    ----------------------------
    Please further provide for method "petal":
        block_length : integer specifying the number of left out decadals 
                        after the postprocessed start year


    Please further provide for method "oos" and "single_split":
        training_period: str, e.g. '1961:1990', specifying the years used for training only. 
                         The first predicted year is the one after the last training year, 
                         i.e. 1991 in the example

    -----------------------------
    Output: 
    A tuple (data_train, data_veri)
        data_train: data set for training
        data_veri: data set for verification
    ''' 

    # Registry of Methods
    CV_METHODS = {
        "petal": get_cv_idx_petal,
        "oos": get_cv_idx_oos,
        "ferro": get_cv_idx_ferro,
        "bayes": get_cv_idx_bayes,
        "hybrid_bayes": get_cv_idx_hbayes,
    }

    # check availability of method
    try:
        cv_func = CV_METHODS[method]
    except KeyError:
        available = ", ".join(CV_METHODS)
        raise ValueError(
            f"Unknown cv-method '{method}'. "
            f"Available methods: {available}"
        )

    # check kwargs completeness for specified method
    params = {**kwargs}
    if method in ["petal", "ferro", "bayes", "hybrid_bayes"]:
        block_length = params["block_length"]
        if block_length is None:
            raise ValueError("Parameter block_length has to be set for methods"\
                             "'petal', 'ferro', 'bayes' and 'hybrid_bayes'.")

    if method in ["oos",]:
        training_period = params["training_period"]
        if training_period is None:
            raise ValueError("Parameter training_period has to be set for method 'oos'.")
    
    sig = inspect.signature(cv_func)
    valid_params = sig.parameters.keys()

    valid_kwargs = {}
    ignored_kwargs = {}

    for key, value in kwargs.items():
        if key in valid_params:
            valid_kwargs[key] = value
        else:
            ignored_kwargs[key] = value
    
    # get time information from data
    y_obs = data["obs_year"].values
    init = data["start_year"].values
    nstart = len(np.unique(init))
    
    # check for compatibility of iteration and number of available start years
    if iter>= nstart:
        print(f"Iteration {iter} outside data, return None-type object")
        return(None,None)
    
    # get cv-indices
    return cv_func(iter, data, **valid_kwargs)


def get_valid_cv_iterations(start_year, obs_year, **kwargs):
    
    cv_method = kwargs.get("cv_method")
    block_length = kwargs.get("block_length")
    training_period = kwargs.get("training_period")
    nstart = len(np.unique(np.asarray(start_year)))
    
    # construct test-df
    df_cv = pd.DataFrame({"start_year": start_year, "obs_year":obs_year})

    # loop over start_years
    cv_iter_valid = []
    for i in range(nstart):
        if prepare_cv(
            df_cv,
            iter=i,
            training_period=training_period, 
            block_length=block_length,
            method = cv_method
        )[0] is not None:
            cv_iter_valid.append(i)
    
    return cv_iter_valid
