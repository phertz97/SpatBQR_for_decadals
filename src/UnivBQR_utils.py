'''
Functions for Bayesian QR data preparation, model fitting with Stan in parallel and simple verification. 
This version uses cmdstanpy instead of pystan (2.0.0) and implements a gridcell-wise processing (3.0.0).
'''

__all__ = [
    "read_data",
    "init_output_ds",
    "write_output",
    "prepare_gridcell_data",
    "prepare_cv",
    "fit_cv_iteration",
    "quantile_score",
    "shift_lon",
    "run_refs",
    "predict_clim_quantile",
    "seconds_per_month", 
    "sec_per_month_vector",
    ]

__version__ = "3.0.0"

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

from .SBQR_functions import get_absolute_time

############
# Read data
############

def read_data(filename_fc, filename_obs):

    # read observation data
    
    ds_obs = xr.open_dataset(filename_obs)#, chunks={"time":31})
    ds_fc = xr.open_dataset(filename_fc)
    
    # Select Lon-Lat Box from observations
    
    lonmin = ds_fc.lon.min()
    lonmax = ds_fc.lon.max()
    latmin = ds_fc.lat.min()
    latmax = ds_fc.lat.max() + 0.00001 # correction necessary for selecting the whole slice
    
    # Shift longitude coordinate of global files, in case the prediciton longitude is defined on [-180,180] instead of [0,360]
    if lonmin<0 or lonmax<0:
        ds_obs = shift_lon(ds_obs)
    
    # Select box in global files
    ds_obs = ds_obs.sel(lon=slice(lonmin,lonmax), lat=slice(latmin,latmax))

    # Check dimensions
    if ds_obs.lon.shape != ds_fc.lon.shape:
        raise ValueError("Longitude vectors of prediction and observation files do not match. Please verify input.")
    if ds_obs.lat.shape != ds_fc.lat.shape:
        raise ValueError("Latitude vectors of prediction and observation files do not match. Please verify input.")

    return((ds_fc,ds_obs))
    
def init_output_ds(
        ds_pred: xr.Dataset,
        ds_obs: xr.Dataset,
        cv_iter:list,
        variable:str,
        q_level:float,
        file_config: dict()
    ):
    """
    Subroutine to create the 4 initial netcdf files for storing observations, 
    climatology prediciton, raw prediction and calibrated prediction.

    Parameters:
    -----------
    ds_pred: xr.Dataset
        prediction data set
    ds_obs: xr.Dataset
        observation data set
    cv_iter: list of int
        list of available CV-iterations
    variable: str
        variable name
    q_level: float
        target quantile for calibration
    file_config: dict
        dictionary to support file naming. It needs to contain the following elements:
            mod_name
            output_dir
            cv_method
            file_tag (i.e. "", or "monthly")

    Returns:
    --------
    No return value.
    
    """

    # parse parameters for file naming
    mod_name = file_config["mod_name"]
    if mod_name is None:
        raise ValueError("Missing mode_name in file_config.")
    output_dir = file_config["output_dir"]
    if output_dir is None:
        raise ValueError("Missing output_dir in file_config.")
    cv_method = file_config["cv_method"]
    if cv_method is None:
        raise ValueError("Missing cv_method in file_config.")
    file_tag = file_config["file_tag"]
    if file_tag is None:
        raise ValueError("Missing file_tag in file_config.")

    # check compatibility of ds_pred and ds_obs
    lon = ds_pred.lon.values
    lat = ds_pred.lat.values
    lon_obs = ds_obs.lon.values
    lat_obs = ds_obs.lat.values
    if len(lon)!=len(lon_obs) or len(lat)!=len(lat_obs):
        raise ValueError("par_namesDimension mismatch between observation and prediction files")

    # create dataset to store results (one for each quantile, to save RAM)
    ds_out = xr.Dataset(
        coords = { 
            "init": ds_pred.start_year.values[cv_iter], 
            "time": ds_pred.time.values,
            "lat":lat,
            "lon":lon
        }
    )
    # assign lead year coordinate
    ds_out = ds_out.assign_coords(
        lead_year= (
            ("init","time"), 
            ds_pred.isel(ensemble=0).lead_year.values[cv_iter,:] + 1
        )
    )
    ds_out['lead_year'].attrs = {
        'standard name': 'lead year',
        'long_name' : 'lead year',
        'units' : 'year',
    }
    ds_out['time'].attrs = {
        'standard_name': 'time',
        'long_name': 'days since initialization, counting only July',
        'units': 'days',
        'axis': 'T'
    }
    ds_out['init'].attrs = {
        'standard_name': 'init',
        'long_name': 'initialization year',
        'units': 'year',
        'axis': 'R'
    }
    ds_out['lat'].attrs.update({
        'standard_name': 'latitude',
        'long_name': 'latitude',
        'units': 'degrees_north'
    })
    ds_out['lon'].attrs.update({
        'standard_name': 'longitude',
        'long_name': 'longitude',
        'units': 'degrees_east'
    })
    
    # add absolute time coordinate
    ds_out = get_absolute_time(ds_out, init_coord="init")
    
    # create spatial data set for raw forecast, observations and climatology forecast
    ds_raw = ds_out.copy()
    ds_obs_out = ds_out.copy()
    ds_clim = ds_out.copy()
    
    # initialize prediction array for storing
    varname = f"{variable}_q{str(int(q_level*100)).zfill(2)}" # e.g. tasmax_q01 -tasmax_q99
    obsname = f"{variable}"
    
    q_pred_field = xr.DataArray(
        np.full((        
            len(cv_iter), # init
            len(ds_pred.time),
            len(lat), # lat
            len(lon), #lon
        ), np.nan),
        coords = { 
            "init": ds_pred.start_year.values[cv_iter], 
            "time": ds_pred.time.values,
            "lat":lat,
            "lon":lon
        },
        dims =  (
            "init", 
            "time", 
            "lat",
            "lon"),
        name = varname     
    )
    
    raw_pred_field = q_pred_field.copy()
    clim_field = q_pred_field.copy()
    obs_field = q_pred_field.copy().rename(obsname)

    ### assign empty arrays to datasets

    ds_out[varname] = q_pred_field
    ds_raw[varname] = raw_pred_field
    ds_clim[varname] = clim_field
    ds_obs_out[obsname] = obs_field
    
    # ~~file attributes ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    long_name_orig = ds_pred[variable].attrs["long_name"]
    
    # calibrated forecast
    ds_out[varname].attrs["units"] = ds_pred[variable].attrs["units"]
    ds_out[varname].attrs["long_name"] = f"{int(q_level*100)}th percentile of {long_name_orig}"
    ds_out.attrs.update({
        'Conventions': 'CF-1.8',
        'history': 'Created with xarray + CF conventions',
        'title': f'{mod_name} predictions for the {q_level:.2f}-quantile of {variable}',
        'institution': 'University of Bonn, Institute of Geosciences, Meteorology Section',
        'source': 'Own calculations',
        'history': 'Created ' + xr.coding.times.format_timestamp(pd.Timestamp.now()),
    })
    
    # raw forecast
    ds_raw[varname].attrs["units"] = ds_pred[variable].attrs["units"]
    ds_raw[varname].attrs["long_name"] = f"{int(q_level*100)}th percentile of {long_name_orig}"
    ds_raw.attrs.update({
        'Conventions': 'CF-1.8',
        'history': 'Created with xarray + CF conventions',
        'title': f'raw MPI-ESM-1-2-LR predictions for the {q_level:.2f}-quantile of {variable}',
        'institution': 'University of Bonn, Institute of Geosciences, Meteorology Section',
        'source': 'Own calculations',
        'history': 'Created ' + xr.coding.times.format_timestamp(pd.Timestamp.now()),
    })
    
    # sclimatology forecast
    ds_clim[varname].attrs["units"] = ds_pred[variable].attrs["units"]
    ds_clim[varname].attrs["long_name"] = f"{int(q_level*100)}th percentile of {long_name_orig}"
    ds_clim.attrs.update({
        'Conventions': 'CF-1.8',
        'history': 'Created with xarray + CF conventions',
        'title': f'Climatology predictions for the {q_level:.2f}-quantile of {variable}',
        'institution': 'University of Bonn, Institute of Geosciences, Meteorology Section',
        'source': 'Own calculations',
        'history': 'Created ' + xr.coding.times.format_timestamp(pd.Timestamp.now()),
    })
    
    # observations
    ds_obs_out[obsname].attrs = ds_obs[variable].attrs
    ds_obs_out.attrs.update({
        'Conventions': 'CF-1.8',
        'history': 'Created with xarray + CF conventions',
        'title': f'ERA5 observations of {variable}',
        'institution': 'University of Bonn, Institute of Geosciences, Meteorology Section',
        'source': 'Own calculations',
        'history': 'Created ' + xr.coding.times.format_timestamp(pd.Timestamp.now()),
    })

    # ~~ Writing files ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    # create output directories
    os.makedirs(f"{output_dir}q{q_level*100:.0f}/{mod_name}", exist_ok=True)
    os.makedirs(f"{output_dir}q{q_level*100:.0f}/Raw", exist_ok=True)
    os.makedirs(f"{output_dir}Obs", exist_ok=True)
    os.makedirs(f"{output_dir}q{q_level*100:.0f}/Clim", exist_ok=True)

    # filenames
    filename_fc_cal = f"{output_dir}q{q_level*100:.0f}/{mod_name}/{mod_name}_{cv_method}_predictions_q{q_level:.2f}.nc"
    filename_fc_raw = f"{output_dir}q{q_level*100:.0f}/Raw/raw_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_fc_clim = f"{output_dir}q{q_level*100:.0f}/Clim/climatology_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_obs = f"{output_dir}Obs/observations_{cv_method}{file_tag}.nc"

    # write files
    ds_out.to_netcdf(filename_fc_cal)
    ds_raw.to_netcdf(filename_fc_raw)
    ds_clim.to_netcdf(filename_fc_clim)
    ds_obs_out.to_netcdf(filename_obs)

def write_output(
        data_sets:dict,
        write_obs:bool,
        ilon:int,
        ilat:int,
        file_config:dict,
    ):
    """
    Writes the output for one grid cell to the specified files.
    """
    # parse parameters for file naming
    mod_name = file_config["mod_name"]
    if mod_name is None:
        raise ValueError("Missing mode_name in file_config.")
    output_dir = file_config["output_dir"]
    if output_dir is None:
        raise ValueError("Missing output_dir in file_config.")
    cv_method = file_config["cv_method"]
    if cv_method is None:
        raise ValueError("Missing cv_method in file_config.")
    file_tag = file_config["file_tag"]
    if file_tag is None:
        raise ValueError("Missing file_tag in file_config.")
    q_level = file_config["q_level"]
    if q_level is None:
        raise ValueError("Missing q_level in file_config.")
    variable = file_config["variable"]
    if variable is None:
        raise ValueError("Missing variable in file_config.")

    # get varnames
    varname = f"{variable}_q{str(int(q_level*100)).zfill(2)}" # e.g. tasmax_q01 -tasmax_q99
    obsname = f"{variable}"
    
    # filenames
    filename_fc_cal = f"{output_dir}q{q_level*100:.0f}/{mod_name}/{mod_name}_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_fc_raw = f"{output_dir}q{q_level*100:.0f}/Raw/raw_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_fc_clim = f"{output_dir}q{q_level*100:.0f}/Clim/climatology_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_obs = f"{output_dir}Obs/observations_{cv_method}{file_tag}.nc"

    # write calibrated forecast
    ds_cal = nc.Dataset(filename_fc_cal, "r+") 
    var = ds_cal.variables[varname]
    var[:, :, ilat, ilon] = data_sets["fc_cal"] 
    ds_cal.close()

    # write raw forecast
    ds_raw = nc.Dataset(filename_fc_raw, "r+") 
    var = ds_raw.variables[varname]
    var[:, :, ilat, ilon] = data_sets["fc_raw"] 
    ds_raw.close()

    # write calibrated forecast
    ds_clim = nc.Dataset(filename_fc_clim, "r+") 
    var = ds_clim.variables[varname]
    var[:, :, ilat, ilon] = data_sets["fc_clim"] 
    ds_clim.close()

    # write calibrated forecast
    if write_obs==True:
        ds_out = nc.Dataset(filename_obs, "r+") 
        var = ds_out.variables[obsname]
        var[:, :, ilat, ilon] = data_sets["obs"] 
        ds_out.close()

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

# prepare predcitor matrix from data and model configuration. Trend is currently fixed at 1
def prepare_pred_matrix(data, **kwargs):

    # get kwargs
    ncoef = kwargs.get("ncoef")
    pol_degr = kwargs.get("pol_degr")
    pred_i = kwargs.get("pred_i")
    drift_flag = kwargs.get("drift_flag")
    #ncoef_per_pred = kwargs.get("ncoef_per_pred")

    # read lead time polynomials
    pols = pd.read_csv("lead_time_polynomials.csv").values[:,:pol_degr]
    ly_idx = (data["lead_year"].values - 1).astype("int32")
    pols_long = pols[ly_idx,:]

    # start matrix construction
    
    # intercept
    Xmat_i = np.column_stack((np.repeat(1,data.shape[0]),
                          data["t"]))
    for pol in range(pol_degr):
        Xmat_i = np.column_stack((Xmat_i,
                          pols_long[:,pol],
                          data["t"]*pols_long[:,pol]))

    Xmat = Xmat_i
    
    if pred_i[0]:
        # ensemble mean part
        if drift_flag[0]:
            #mean_mat = Xmat_i*np.tile(data["ensmean"].values,(ncoef_per_pred,1)).T
            mean_mat = Xmat_i*np.tile(data["ensmean"].values,(Xmat_i.shape[1],1)).T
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
    # calculate anomalies
    if fit_config["anom_flag"]==True:
        df = calc_anomalies(data_train,data_veri, fit_config["standardize"])
        data_train, data_veri = df["df_train"], df["df_veri"]

        if fit_config["standardize"]==True:
            model_config["sd_X"] = df["sd_X"]
            model_config["sd_y"] = df["sd_y"]

    # get individually standardized init-vector ["t"]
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
    # prepare data for model fit
    fit_data_train = prepare_fit_data(data_train, **model_config)
    fit_data_veri = prepare_fit_data(data_veri, **model_config)

    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Train model and save fit results
    # Write to JSON-file
    with open(f"tmp/fit_data_{cv_idx}.json", "w") as f:
        json.dump(fit_data_train, f, indent=2)
    fit = fit_model(model,  f"tmp/fit_data_{cv_idx}.json", **stan_config)
    
    q_level = fit_config.get("q_level")
    
    if cv_idx==50:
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
            "obs_veri":data_veri["y"].values})

###################
# Helper functions
###################

def shift_lon(ds:xr.Dataset, lon_name:str="lon") -> xr.Dataset:
    """Shift longitudes from 0-360 to -180-180 while keeping lon attributes."""
    # copy old coordinate + attributes
    lon = ds[lon_name]
    lon_attrs = lon.attrs.copy()

    # Calculate new longitude
    new_lon = ((lon + 180) % 360) - 180
    new_lon.attrs = lon_attrs  # use old attributes

    # insert new coordinate and sort data set
    ds = ds.assign_coords({lon_name: new_lon})
    ds = ds.sortby(lon_name)
    
    return ds

def seconds_per_month(start_year: int, end_year: int, month: int) -> np.ndarray:
    """
    Returns an array containing the number of seconds per month in every year
    from start_year to end_year, accounting for leap years in case month is February.

    Parameters:
    -----------
    start_year : int
        First year (included)
    end_year : int
        Last year (included)
    month : int
        month (1=Jan, 12=Dec)

    Returns:
    --------
    np.ndarray
        Array of length (end_year - start_year + 1) with seconds per month
    """
    years = np.arange(start_year, end_year + 1)
    seconds = np.array([
        monthrange(year, month)[1] * 24 * 3600
        for year in years
    ])
    return seconds

def sec_per_month_vector(month, year) -> np.ndarray:
    """
    Returns an array containing the number of seconds per month in every year
    from start_year to end_year, accounting for leap years in case month is February.

    Parameters:
    -----------
    month: vector int with months
        First year (included)
    year : vetor int with years
        Last year (included)

    Returns:
    --------
    np.ndarray
        Array of length (month) with seconds per month
    """
    seconds = np.array([
        monthrange(y, m)[1] *24*3600 
        for y,m in zip(year,month)])
    return seconds

