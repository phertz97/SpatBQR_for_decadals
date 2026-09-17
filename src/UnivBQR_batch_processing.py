'''
Functions for Bayesian QR data preparation, model fitting with Stan in parallel and simple verification. 
This version uses cmdstanpy instead of pystan (2.0.0) and implements a gridcell-wise processing (3.0.0).
'''

__all__ = [
    "prepare_gridcell_data",
    "prepare_cv",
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
from file_handling import write_parameter_set
from data_preprocessing import prepare_gridcell_data, prepare_cv, prepare_pred_matrix, calc_anomalies, prepare_fit_data

#################################
# Functions for model fitting
#################################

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

#################################
# Functions for prediction
#################################

def predict_model(fit, # pd.DataFrame, containing only the posterior samples in order, regression coefficients named "beta.{index}", scale named "sigma"
                  new_data, # np.ndarray, each column for 1 covariate #
                  method = "posterior mean", **kwargs):

    # make sure, fit is an array
    #if not isinstance(fit, np.ndarray):
        #fit = fit.values
    
    # use posterior predictvie mean
    if method == "posterior mean":
        # predictive samples
        posterior_samples = np.zeros((fit.shape[0],new_data.shape[0]))
        
        for k in range(fit.shape[0]):
            posterior_samples[k,:] = (fit.filter(like="beta").loc[k,:].values * new_data).sum(axis=1)
        
        predictions = posterior_samples.mean(axis=0)

    elif method == "posterior mean offset":
        
        # predictive samples
        posterior_samples = np.zeros((fit.shape[0],new_data.shape[0]))
        
        for k in range(fit.shape[0]):
            posterior_samples[k,:] = (fit.filter(like="beta").loc[k,:].values * new_data).sum(axis=1) + fit.y_corr.loc[k]
        
        predictions = posterior_samples.mean(axis=0)
        
    elif method == "posterior sampling":
        # predictive samples
        posterior_samples = np.zeros((fit.shape[0],new_data.shape[0]))
        
        q_level = kwargs.get("q_level")
        if q_level is None:
            raise ValueError("Parameter q_level has to be set for method 'posterior sampling'.")
        
        for k in range(fit.shape[0]):
            mu = (fit.filter(like="beta").loc[k,:].values * new_data).sum(axis=1)
            posterior_samples[k,:] = scp.stats.laplace_asymmetric.rvs(kappa=(1-q_level)/q_level, loc= mu, scale = 1/fit.sigma.loc[k])
        
        predictions = posterior_samples.mean(axis=0)#np.quantile(posterior_samples,q_level,axis=0) 
    
    else:
        raise ValueError(f"Unknown method: {method}.")

    return(predictions)

def predict_clim_quantile(obs, n, tau):
    return(np.repeat(np.quantile(obs,tau), n))

#################################
# Functions for data verification
#################################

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

#################################
# Main execution function
#################################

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
        df = calc_anomalies(data_train,data_veri, fit_config["standardize"])
        data_train, data_veri = df["df_train"], df["df_veri"]

        if fit_config["standardize"]==True:
            model_config["sd_X"] = df["sd_X"]
            model_config["sd_y"] = df["sd_y"]

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # prepare data for model fit
    fit_data_train = prepare_fit_data(data_train, **model_config)
    fit_data_veri = prepare_fit_data(data_veri, **model_config)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Train model and save fit results
    # Write to JSON-file
    with open(f"tmp/fit_data_{cv_idx}.json", "w") as f:
        json.dump(fit_data_train, f, indent=2)
    fit = fit_model(model,  f"tmp/fit_data_{cv_idx}.json", **stan_config)

    # write estimated coefficients
    par_names = model_config.get("par_names")
    params = fit.loc[:,par_names].mean().values

    # predict
    q_level = fit_config.get("q_level")
    
    if cv_idx==100:
        save_fits = True

    else:
        save_fits = False

    if save_fits==True:
        output_dir = fit_config.get("fit_dir")

        mod_name = model_config.get("mod_name")
        output_dir = f"{output_dir}{mod_name}/model_fits/"
        icell = fit_config.get("icell")
        cv_method = cv_config.get("method")
        file_path = os.path.join(output_dir ,f"{mod_name}_{q_level:.2f}_CV_fit_{cv_idx}_{cv_method}_cell_{icell}.csv")

        # check existence of output-directoy
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        fit.to_csv(file_path, index=False)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # predict model
    preds_model = predict_model(fit, new_data=np.array(fit_data_veri["X"]), method=fit_config.get("prediction_method") ,q_level=q_level)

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
    preds_raw = data_veri["fg"].values

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # get verifying observations
    obs_veri = fit_data_veri["y"]

    
    # rescale predictions
    if fit_config["standardize"]==True:
        preds_model *= model_config["sd_y"] # I do *not* need predictor sd, but observation sd for rescaling
        preds_clim *= model_config["sd_y"]
        preds_raw *= model_config["sd_y"]
        obs_veri *= model_config["sd_y"]
    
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

