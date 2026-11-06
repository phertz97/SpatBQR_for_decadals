'''
Functions for Bayesian QR data preparation, model fitting with Stan in parallel and simple verification. 
This version uses cmdstanpy instead of pystan (2.0.0) and implements a gridcell-wise processing (3.0.0).
'''

__all__ = [
    "prepare_pred_matrix",
    "prepare_fit_data",
    "fit_cv_iteration",
    "quantile_score",
    "run_refs",
    "predict_clim_quantile",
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
import os
from pathlib import Path
from copy import deepcopy
from calendar import monthrange
import io
import contextlib
import json

from src.SBQR_utils import get_absolute_time, shift_lon
from src.file_handling import write_parameter_set
from src.data_preparation import prepare_gridcell_data
from src.cross_validation import prepare_cv

# -----------------------------------------------------------------------------
# Functions forta Preprocessing
# -----------------------------------------------------------------------------
    
# function for calculating anomalies
def calc_anomalies(x_train, x_veri, **kwargs):
    
    # get data
    df_train = deepcopy(x_train)
    df_veri = deepcopy(x_veri)

    # calculate means
    mu_X = df_train["ens_mean"].values.mean()
    mu_y = df_train["y"].values.mean()
    
    # shift values around eman
    df_train[["ens_mean","raw_quantile"]] = df_train[["ens_mean","raw_quantile"]] - mu_X
    df_train["y"] = df_train["y"] - mu_y
    df_veri[["ens_mean","raw_quantile"]] = df_veri[["ens_mean","raw_quantile"]] - mu_X
    df_veri["y"] = df_veri["y"] - mu_y
    
    # output    
    return({"df_train":df_train, "df_veri":df_veri})

def prepare_pred_matrix(data, **kwargs):

    # get kwargs
    pol_degr = kwargs.get("pol_degr")
    incl_mean = kwargs.get("incl_mean")
    trend_model = kwargs.get("trend_model")

    # read lead time polynomials
    pols = pd.read_csv("src/lead_time_polynomials.csv").values[:,:pol_degr]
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
    
    # ensemble mean part
    ncoef_per_pred = Xmat_i.shape[1]
    if incl_mean==True:
        mean_mat = Xmat_i*np.tile(data["ens_mean"].values,(ncoef_per_pred,1)).T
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
  
    # construct data frame
    N = data.shape[0]
    
    # construct predictor matrix from data
    Xmat = prepare_pred_matrix(data,**kwargs)
    K = Xmat.shape[1]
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

# -----------------------------------------------------------------------------
# Functions for model fitting
# -----------------------------------------------------------------------------

# pass model code and data to Stan, built model and sample with configuration
def fit_model(model,data,verbose=False,**kwargs):
    """
    Fit a Stan model with custom defaults, but allow overriding via kwargs. 
    The model is run silently, suppressing all console output.
    
    Parameters
    ----------
    model : str
        Stan model, i.e. the compiled file
    data : dict
        Data for Stan model.
    verbose : bool
        Flag whether the Stan produces console output or not. If False, 
        the sampler output is redirected to a temporary StringIO Object.
    **kwargs : optional
        Optional parameters to pass to `sample`, e.g., num_chains, num_samples, num_warmup.
    
    Returns
    -------
    pandas.DataFrame
        Posterior samples as DataFrame.
    """

    # custom default-values
    defaults = {
        "num_chains": 1,
        "num_samples": 1000,
        "num_warmup": 500,
        "save_warmup": False,
    }
    
    # overwrite defaults in case of kwargs
    stan_config = {**defaults, **kwargs}

    # build and sample, silently if desired
    if verbose==True:
        fit = model.sample(
            data=data,
            chains = stan_config["num_chains"],
            iter_warmup = stan_config["num_warmup"],
            iter_sampling = stan_config["num_samples"],
            seed = 1234,
            show_console=True
        )
    else:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fit = model.sample(
                data=data,
                chains = stan_config["num_chains"],
                iter_warmup = stan_config["num_warmup"],
                iter_sampling = stan_config["num_samples"],
                seed = 1234,
                show_console=False
            )
    
    return fit.draws_pd()

# -----------------------------------------------------------------------------
# Functions for prediction
# -----------------------------------------------------------------------------

def predict_model(fit, # pd.DataFrame of posterior samples in order, regression coefficients "beta.{i}" and scale "sigma"
                  new_data, # np.ndarray, each column for 1 covariate #
                  **kwargs):
    """
    Generate quantile point forecasts. Prediction method: posterior predictive mean.
    """
    
    # use posterior predictive samples with offset
    posterior_samples = np.zeros((fit.shape[0],new_data.shape[0]))   
    for k in range(fit.shape[0]):
        posterior_samples[k,:] = (fit.filter(like="beta").loc[k,:].values * new_data).sum(axis=1) + fit.y_corr.loc[k]

    # apply mean
    predictions = posterior_samples.mean(axis=0)

    return(predictions)

def predict_clim_quantile(obs, n, tau):
    return(np.repeat(np.quantile(obs,tau), n))

# -----------------------------------------------------------------------------
# Functions for data verification
# -----------------------------------------------------------------------------

def quantile_score(y,x,tau):
    """
    Parameters:
    -----------
    y: np.ndarray
        observation vector
    x: np.ndararray
        quantile prediction vector
    tau: float
        quantile to be evaluated

    Returns:
    --------
    loss : np.ndarray
        quantile score for quantile tau
    """
    diff = y-x
    loss = (tau - (diff<0))*diff
    
    return(loss)

# -----------------------------------------------------------------------------
# Main execution function for looping
# -----------------------------------------------------------------------------

def fit_cv_iteration(cv_idx,
              model,
              data,
              fit_config, # dictionary containing execution parameters
              cv_config, # dictionary containing arguments for the prepare_cv()
              model_config, # dictionary containing arguments passed to create_predictor_matrix()
              stan_config, # dictionary containing arguments passed to fit_model()
              save_fits = False,
              **kwargs
             ):
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # apply CV
    data_train, data_veri = prepare_cv(data,cv_idx,**cv_config)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # individually standardize t-predictor
    training_years = np.unique(data_train.start_year.values)
    verification_years = np.unique(data_veri.start_year.values)
    years_norm = np.unique(np.concatenate((training_years,verification_years)))
    yt_min = years_norm.min()
    yt_max = years_norm.max()
    yt_mapping = -0.5 + (years_norm - yt_min)/(yt_max-yt_min)
    yt_mapping = pd.Series(yt_mapping, index=years_norm)
    data_train["t"] = data_train["start_year"].map(yt_mapping)
    data_veri["t"] = data_veri["start_year"].map(yt_mapping)
    
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~    
    # calculate anomalies
    if fit_config["anom_flag"]==True:
        df = calc_anomalies(data_train, data_veri)
        data_train, data_veri = df["df_train"], df["df_veri"]

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # prepare data for model fit
    fit_data_train = prepare_fit_data(data_train, **model_config)
    fit_data_veri = prepare_fit_data(data_veri, **model_config)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # train model and save fit results
    # write to JSON-file
    with open(f"tmp/fit_data_{cv_idx}.json", "w") as f:
        json.dump(fit_data_train, f, indent=2)
    fit = fit_model(model,  f"tmp/fit_data_{cv_idx}.json", **stan_config)

    # write estimated coefficients
    par_names = model_config.get("par_names")
    params = fit.loc[:,par_names].mean().values

    # predict
    q_level = fit_config.get("q_level")

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # predict model
    preds_model = predict_model(fit, new_data=np.array(fit_data_veri["X"]), q_level=q_level)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # predict climatology
    # find first indices of each observed year
    years_obs = np.unique(data_train["obs_year"])

    # find slices for each year
    yind_start = [np.where(data_train["obs_year"]==y)[0][0] for y in years_obs]
    yind_end = []
    for y in range(len(yind_start)):
        idx = yind_start[y]
        while data_train["obs_year"].iloc[idx]==years_obs[y]:
            if data_train["obs_year"].iloc[idx]!=years_obs[y]:
                break
            idx += 1
        yind_end.append(idx)

    # construct single index vector from yind_start and yind_en
    obs_idx = []
    for y in range(len(yind_start)):
        obs_idx.extend(list(range(yind_start[y],yind_end[y])))

    # select data
    obs_train = data_train["y"].iloc[obs_idx] # make sure to not use observations multiple times
    preds_clim = predict_clim_quantile(obs=obs_train, n=fit_data_veri["N"], tau=fit_config["q_level"])

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # select raw predictions
    preds_raw = data_veri["raw_quantile"].values

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # get verifying observations
    obs_veri = fit_data_veri["y"]
    
    # calculate quantile score
    qs_fold_model = quantile_score(fit_data_veri["y"], preds_model, tau=fit_config["q_level"])
    qs_fold_clim = quantile_score(fit_data_veri["y"], preds_clim, tau=fit_config["q_level"])
    qs_fold_raw = quantile_score(fit_data_veri["y"], preds_raw,  tau=fit_config["q_level"])
    
    return({"fc_cal":preds_model, 
            "fc_clim":preds_clim, 
            "fc_raw": preds_raw,
            "qs_cal":qs_fold_model, 
            "qs_clim":qs_fold_clim, 
            "qs_raw":qs_fold_raw,
            "obs_veri":data_veri["y"].values,
            "param_fit":params})

