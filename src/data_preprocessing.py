'''
Preprocessing steps for UnivBQR, including grid cell selection, cross-validation and anomaly calculation.
'''

__all__ = [
    "prepare_gridcell_data",
    "prepare_cv",
    "calc_anomalies",
    "prepare_pred_matrix",
    "prepare_fit_data"
]

__version__ = "3.0.1"

# maths and data analysis
import numpy as np
import pandas as pd
import scipy as scp
import xarray as xr
import netCDF4 as nc

# Stan
import cmdstanpy

# technical packages: time handling, file tree handling
import time
#from tqdm import tqdm
#import shutil
import os
from pathlib import Path
from copy import deepcopy
from calendar import monthrange
import io
import contextlib
import json

from utils import get_absolute_time, shift_lon

######################
# Grid cell selection
######################

def prepare_gridcell_data(
        ds_pred,
        ds_obs,
        ilon, 
        ilat,
        q_level:float,
        fit_monthly:bool=True,
        nday_per_month:int=31
    ):
    """
    Selects the grid cell data from ds_pred and ds_obs
    and provides them in the data frame as needed for model estimation.
    """
    
    # get time parameters
    variable = list(ds_pred.data_vars)[0]
    decadal_len = len(ds_pred.time)
    init = ds_pred.start_year.values
    nstart = len(init)
    nlead = len(np.unique(ds_pred.lead_year.values))
    
    # select grid cell
    ts_obs = ds_obs.isel(lon=ilon, lat=ilat)
    ts_fc = ds_pred.isel(lon=ilon, lat=ilat)
    
    ######################
    # prepare data frame
    ######################
    
    data = pd.DataFrame()
    ens_mean = ts_fc[variable].mean(dim="ensemble")
    if fit_monthly==True:
        da_coarse = ens_mean.copy().coarsen({"time":nday_per_month}).mean()
        data_input = np.repeat(da_coarse.data, nday_per_month, axis=ens_mean.get_axis_num("time"))
        ens_mean = ens_mean.isel({"time": slice(data_input.shape[ens_mean.get_axis_num("time")])}).copy(data=data_input)
    data["ensmean"] = ens_mean.values.flatten()
    if fit_monthly==True:
        axis = ts_fc[variable].get_axis_num("time")
        L = ts_fc[variable].sizes["time"] // nday_per_month * nday_per_month
        
        da_trim = ts_fc[variable].isel({"time": slice(L)})

        # find new shape
        new_shape = list(da_trim.shape)
        new_shape[axis] = L // nday_per_month
        new_shape.insert(axis + 1, nday_per_month)

        # reshape data
        data_input = da_trim.data.reshape(new_shape)
        da_blocked = xr.DataArray(
            data_input,
            dims=(
                da_trim.dims[:axis]
                + (f"time_block", f"time_inner")
                + da_trim.dims[axis + 1:]
            ),
            coords={k: v for k, v in da_trim.coords.items() if k != "time"},
        )

        # calculate quantiles
        da_q = da_blocked.quantile(
            q_level,
            dim=(f"time_inner", "ensemble"),
        )

        # reshape output back
        data_full = np.repeat(da_q.data, nday_per_month, axis=axis-1)
        raw_quantile = da_trim.isel(ensemble=0).copy(data=data_full)
    else:
        raw_quantile = ts_fc[variable].quantile(q_level,dim="ensemble")
    data["fg"] = raw_quantile.values.flatten()
    data["lead_year"] = ds_pred.lead_year.isel(ensemble=0).values.flatten().astype("int") + 1
    
    # prepare time axes
    sy_mat = np.tile(init,(decadal_len,1)).T
    data["start_year"] = sy_mat.flatten()
    data["obs_year"] = data["start_year"] + data["lead_year"]
    data["t"] = (data["start_year"] - int(init.mean()))/(init.max() - init.min())
    
    # prepare observation matrix
    ymat = np.zeros_like(ds_pred.lead_year.isel(ensemble=0).values, dtype="float64") #[NSTART,DECADAL_LEN]
    for sy in range(nstart):
        start = str(ds_pred.start_year.values.min()+sy+1)
        end = str(ds_pred.start_year.values.min()+sy+nlead)
        ymat[sy,:] = ts_obs.sel(time=slice(start,end))[variable].values
    y_obs = ymat.flatten()
    data["y"] = y_obs

    return data


###################
# Cross-validation
###################

def prepare_cv(data,iter,method,**kwargs):
    '''
    Splits predictor matrix (data) and observation vector (obs) in training and verification data set.
    Two available methods: Pasternack et al. ("petal") and Out-of-sample ("oos").
    The function can be looped over all start years and automatically selects the training data set, following the specified method.

    ----------------------------
    Input data:
    data: pandas.DataFrame; with the following columns: predictor variables, lead_year, start_year, obs_year, t, lead-time polynomials, observations y
    iter: int; number of current iteration; starts at 0 (python convention)

    ----------------------------
    Please further provide for method "petal":
        block_length : integer specifying the number of left out decadals after the postprocessed start year


    Please further provide for method "oos":
        training_period: str, e.g. '1961:1990', specifying the years used for training only. 
                         The first predicted year is the one after the last training year, i.e. 1991 in the example

    -----------------------------
    Output: 
    A tuple (data_train, data_veri)
        Xtrain:       predictor matrix for training
        Xver:         predictor matrix for verification
        obs_train:    training obseravtions
        obs_ver:      observations for verification
    ''' 

    # set configurations
    defaults = {
        "block_length": None,
        "sy_start": None,
        "training_period": None
    }
    params = {**defaults, **kwargs}  # overwrite defaults

    nstart = len(np.unique(data["start_year"].values))
    if iter>= nstart:
        #print(f"Iteration {iter} outside data, return None-type object")
        return(None,None)

    sy_start = data["start_year"].min() 
    sy_vec = data["start_year"] - sy_start + 1 # vector starting with 1
    
    if method=="petal":

        block_length = params["block_length"]
        if block_length is None:
            raise ValueError("Parameter block_length has to be set for method 'petal'.")
        
        # Indizes, die entfernt werden sollen (zyklisch)
        years = np.arange(1, nstart + 1)
        exclude = (np.arange(iter, iter + cv_bl)) % nstart
        mask = np.ones(nstart, dtype=bool)
        mask[exclude] = False
        i_year = years[mask]
        i_cal = np.where((sy_vec.isin(set(i_year))))[0] # for training
    
        # select data for verification
        i_ver = np.where((sy_vec)==iter+1)[0]

    elif method=="oos":
        training_period = params["training_period"]
        if training_period is None:
            raise ValueError("Parameter training_period has to be set for method 'oos'.")

        # parse training period
        try:
            ytrain_start, ytrain_end = training_period.split(":")
        except:
            raise Exception("Parameter training_period requires a string of the form '1961:1990'")

        ntrain = int(ytrain_end) - int(ytrain_start) + 1
        if iter< ntrain:
            #print(f"Iteration {iter} in training period, return None-type object")
            return(None,None)

        # select index based on observed year (training data) and on sy_start (verificatoin)
        i_cal = np.where(data["obs_year"]<=(iter+sy_start))[0]
        #print(f"Start year {iter}; Training data: N={len(i_cal)}")
        i_ver = np.where(sy_vec==(iter+1))[0]

    elif method=="single_split":
        training_period = params["training_period"]
        if training_period is None:
            raise ValueError("Parameter training_period has to be set for method 'oos'.")

        # parse training period
        try:
            ytrain_start, ytrain_end = training_period.split(":")
        except:
            raise Exception("Parameter training_period requires a string of the form '1961:1990'")

        ntrain = int(ytrain_end) - int(ytrain_start) + 1
        if iter>0:
            print(f"Iteration {iter} undefined for method 'single_split'")
            return(None,None)

        # select index based on observed year (training data) and on sy_start (verificatoin)
        i_cal = np.where(data["obs_year"]<=int(ytrain_end))[0]
        print(f"Start year {iter}; Training data: N={len(i_cal)}")
        i_ver = np.where(data["obs_year"]>int(ytrain_end))[0]

    elif method=="ferro":
        block_length = params["block_length"]
        if block_length is None:
            raise ValueError("Parameter block_length has to be set for method 'ferro'.")
        
        # return None for iter < block_length
        if iter < block_length:
            print(f"Iteration {iter} in training period, return None-type object")
            return(None,None)

        # select index based on observed year (training data) and on sy_start (verificatoin)
        i_cal = np.where((data["obs_year"]<=(iter+sy_start))&(data["obs_year"]>=(iter+sy_start-block_length+1)))[0]
        i_ver = np.where(sy_vec==(iter+1))[0]
    
    else:
        raise Exception(f"Unknown cross-validation-method {method}. Select either 'petal', 'oos' or 'single_split'.")

    return((data.loc[i_cal], data.loc[i_ver]))


#####################
# Data Preprocessing
#####################
    
# function for calculating anomalies
def calc_anomalies(x_train, x_veri, standardize=False, **kwargs):
    
    # get data
    df_train = deepcopy(x_train)
    df_veri = deepcopy(x_veri)

    # calculate means
    mu_X = df_train["ensmean"].values.mean()
    mu_y = df_train["y"].values.mean()

    # calculate standard-deviations
    if standardize==True:
        sd_X = df_train["ensmean"].values.std()
        sd_y = df_train["y"].values.std()

    else:
        sd_X = None
        sd_y = None
    
    # shift values around eman
    df_train[["ensmean","fg"]] = df_train[["ensmean","fg"]] - mu_X
    df_train["y"] = df_train["y"] - mu_y
    df_veri[["ensmean","fg"]] = df_veri[["ensmean","fg"]] - mu_X
    df_veri["y"] = df_veri["y"] - mu_y

    # standardize values
    if standardize==True:
        df_train[["ensmean","fg"]] = df_train[["ensmean","fg"]]/sd_X
        df_train["y"] = df_train["y"]/sd_y
        df_veri[["ensmean","fg"]] = df_veri[["ensmean","fg"]]/sd_X
        df_veri["y"] = df_veri["y"]/sd_y
    
    # output    
    return({"df_train":df_train, "df_veri":df_veri, "sd_X":sd_X, "sd_y":sd_y})

def prepare_pred_matrix(data, **kwargs):

    # get kwargs
    ncoef = kwargs.get("ncoef")
    pol_degr = kwargs.get("pol_degr")
    pred_i = kwargs.get("pred_i")
    drift_flag = kwargs.get("drift_flag")
    ncoef_per_pred = kwargs.get("ncoef_per_pred")
    trend_model = kwargs.get("trend_model")

    # read lead time polynomials
    pols = pd.read_csv("lead_time_polynomials.csv").values[:,:pol_degr]
    ly_idx = (data["lead_year"].values - 1).astype("int32")
    pols_long = pols[ly_idx,:]

    # start matrix construction
    
    # intercept
    if trend_model==True:
        Xmat_i = np.column_stack((np.repeat(1,data.shape[0]),
                              data["t"]))
        for pol in range(pol_degr):
            Xmat_i = np.column_stack((
                Xmat_i,
                pols_long[:,pol],
                data["t"]*pols_long[:,pol]
            ))
    else:
        Xmat_i = np.repeat(1,data.shape[0])
        for pol in range(pol_degr):
            Xmat_i = np.column_stack((
                Xmat_i, 
                pols_long[:,pol]
            ))
        

    Xmat = Xmat_i.copy()
    
    if pred_i[0]:
        # ensemble mean part
        if drift_flag[0]:
            mean_mat = Xmat_i*np.tile(data["ensmean"].values,(ncoef_per_pred,1)).T
        else:
            mean_mat = data["ensmean"].values
        Xmat = np.column_stack((Xmat, mean_mat))

    return(Xmat)

def prepare_fit_data(data, **kwargs):
    '''
    Returns a dictionary containing the following:
    
    N: int, number of data points
    K: int, number of coefficients
    X: numpy.ndarray, predictor matrix X[N, K]
    y: numpy.ndarray, observations for training y[N]
    tau: float64, quantile to calibrate

    This function needs to be called for both training and verification data separately.
    '''

    ncoef = kwargs.get("ncoef")
  
    # construct data frame
    N = data.shape[0]
    K = ncoef
    
    # construct predictor matrix from data
    Xmat = prepare_pred_matrix(data,**kwargs)
    if Xmat.shape!=(N,K):
        print(Xmat.shape)
        raise Exception("Something went wrong, ncoef and column number in predictor matrix differ.")
    
    # prepare observations
    y = data["y"].values
    
    ret = {"N":N, "K":K, "X":Xmat.tolist(), "y":y.tolist(), "tau":kwargs.get("q_level")}
    
    # Catch missing quantile
    if "q_level" not in kwargs:
        raise Exception("q_level has to be set.")
    
    
    return(ret)