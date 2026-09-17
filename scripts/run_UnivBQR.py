"""
Generates predictions for UnivBQR, Raw Model, Climatology and Observations.

Update March 6, 2026: implemented grid-cell wise processing and file writing. 
Loop over quantiles was removed again. Version 3.0.1.
"""

# maths and data analysis
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc

# Stan
import cmdstanpy
from cmdstanpy import CmdStanModel

# technical packages: time handling, file tree handling
import time
from tqdm import tqdm
import os
from pathlib import Path
from copy import deepcopy
from joblib import Parallel, delayed
import logging
import io
import contextlib

# functions
from file_handling import read_data, init_output_ds, write_output, create_parameter_file, write_parameter_set
from data_preprocessing import prepare_gridcell_data, prepare_cv, calc_anomalies
from UnivBQR_batch_processing import fit_cv_iteration

# deactivate Stan logging in console
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

#####################
# Meta-configuraions
#####################

new_experiment = False # whether to start a new experiment or continue a past one
create_obsfile = False # whether you want to create a new observation file
cell_min = 100
cell_max = 660

##############################
# data-related configurations
##############################

Experiment = "europe"
fit_monthly = True
q_level = 0.5
trend_model = False

variable = "tasmax"
mon = 7 #"all" # integer. it is possible to use annual means by selecting "all" and time_step="year"
train_period = "1961:1990" # period is only used for training

# anomalies
anom_flag = True
standardize = False

# fit monthly or daily quantiles
nday_per_month = 31
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""

###############################
# model-related configurations
###############################

mod_name = "UnivBQR_no_trend" # also use to distinguish file names

# file path to model code
mod_path = "Stan_models/QR_recal_mod_scale_offset.stan"

# define predictors for quantile model
pred_i = (True, False)   # boolean indexer whether to use 0: ensemble mean, 1: ensemble quantile
drift_flag = (True, True) # whether to use multiply mean with the lead-year-start-year polynomials

# polynomial degree
pol_degr = 3
trend_degr = 1
if trend_model==False:
    trend_degr=0

# prediction type
pred_method = "posterior mean offset"

#########################################
# Cross-validation related configuration
#########################################

cv_method = "ferro" # "oos" or "petal"
cv_bl = 10 # blocklength
ncores = 6 # number of cores for parallel processing

#############################
# Stan related configuration
#############################

# overrides default values
num_chains = 1
num_samples = 150
num_warmup = 100
save_warmup = False

# build stan model
UBQR = CmdStanModel(stan_file=mod_path)

#######################
# parse configurations
#######################

if variable=="tasmax":
    monstr = ["january", "february", "march", "april", "may", "june", 
             "july", "august", "september", "october", "november", "december"][mon-1]

    observation_file = f"../{variable}_day_reanalysis_era5_19600101-20201231_{monstr}_regridded_t63.nc"
    prediction_file = f"../{variable}_day_MPI-ESM-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_{monstr}_{Experiment}.nc"


# parse model parameter configuration
ncoef_per_pred = (pol_degr+1)*(trend_degr + 1)
n_pred = np.sum(pred_i)
ncoef = ncoef_per_pred
for i in range(len(pred_i)):
    if pred_i[i]:
        if drift_flag[i]:
            ncoef += ncoef_per_pred
        else:
            ncoef += 1
    else:
        pass

print(f"Fitting {mod_name} with {ncoef} coefficients...")

########################
# read observation data
########################

ds_pred, ds_obs = read_data(prediction_file,observation_file)

# Parse grid information
lon = ds_pred.lon.values.copy()
lat = ds_pred.lat.values.copy()
nlon = len(lon)
nlat = len(lat)
ncell = nlon*nlat
if cell_max > ncell:
    cell_max=ncell

# Lon lat index grid (for indexing)
lon_i = np.arange(nlon)
lat_i = np.arange(nlat)
idx_grid = np.meshgrid(lat_i, lon_i)
lon_i_grid = idx_grid[1].flatten() # latitude increases first
lat_i_grid = idx_grid[0].flatten()

# Cell index
cell_idx = np.arange(ncell).reshape((nlon,nlat))

#############################################
# Align prediction and observation time axes
#############################################

pred_start_years = ds_pred.start_year.values
obs_years = pd.to_datetime(ds_obs.time).year
nlead = len(np.unique(ds_pred.lead_year.values))

# cut off observations before first predicted year
if obs_years.min() <= pred_start_years[0]:
    obs_year_min = pred_start_years[0] + 1

else:
    obs_year_min = obs_years.min()

# cut off observations after last predicted year
if obs_years.max() > pred_start_years[-1] + nlead:
    obs_year_max = pred_start_years[-1] + nlead

else:
    obs_year_max = obs_years.max()

# cut off decadals predating first observation
if pred_start_years[0] < obs_year_min - 1:
    start_year_min = obs_year_min -1
else:
    start_year_min = pred_start_years.min()

# cut off decadals with unavailable observations at the end
if pred_start_years[-1] + nlead > obs_year_max:
    start_year_max = obs_year_max -10
else:
    start_year_max = pred_start_years.max()

# filter prediction and observation file
ds_pred = ds_pred.sel(start_year=slice(start_year_min,start_year_max))
ds_obs = ds_obs.sel(time=slice(f"{obs_year_min}", f"{obs_year_max}"))

# Clean prediction data set and ensure dimensions [LON, LAT, ENS, START_YEAR, TIME] (because np.array.flatten() is used later on)
ds_pred = ds_pred.transpose("lon", "lat", "ensemble", "start_year", "time")

# Clean up observation data set and ensure dimensions [LON, LAT, TIME]
keep_dims = {"lon", "lat", "time"}
vars_to_keep = [
    v for v, da in ds_obs.data_vars.items()
    if keep_dims.issubset(set(da.dims))
]
ds_obs = ds_obs[vars_to_keep]
ds_obs = ds_obs.transpose("lon", "lat", "time")
    
##############################
# collect fit meta parameters
##############################

nstart = len(ds_pred.start_year.values)
nlead = nlead
nens = len(ds_pred.ensemble.values)
decadal_len = len(ds_pred.time) # length of each prediction time series

# construct start year vectors
init = ds_pred.start_year.values
init_long = np.repeat(init,decadal_len)
init_norm = (init_long - init.mean())/(init.max() - init.min())
ndata_per_cell = len(init_long)

# obtain lead year values
lead_year = ds_pred.lead_year.isel(ensemble=0).values.flatten() +1
obs_year = init_long + lead_year

# find valid time CV-folds
df_cv = pd.DataFrame({"start_year": init_long, "obs_year":obs_year})
cv_iter_valid = []
for i in range(nstart):
    if prepare_cv(
        df_cv,
        iter=i,
        training_period=train_period, 
        block_length=cv_bl,
        method = cv_method
    )[0] is not None:
        cv_iter_valid.append(i)

cv_start_years = init[cv_iter_valid]

#############################################
# Collect final configurations
#############################################

# collect configurations in a dictionary
cv_config, model_config, stan_config = {},{},{}

# construct model configuration
model_config["mod_name"] = mod_name # model name
model_config["nlead"] = nlead # number of lead times (default is 10)
model_config["pol_degr"] = pol_degr # maximal polynomial degree of tau-dependeny
model_config["trend_degr"] = trend_degr # maximal polynomial degree of t-dependency
model_config["trend_model"] = trend_model
model_config["ncoef_per_pred"] = ncoef_per_pred # number of coefficients per predictor variable
model_config["pred_i"] = pred_i # tuple, boolean, whether to use: ensemble mean, ensemble quantile
model_config["drift_flag"] = drift_flag # tuple boolean, whether to construct the predictor coefficient with lead and start time dependency or not
model_config["ncoef"] = ncoef
model_config["standardize"] = False
model_config["q_level"] = q_level
model_config["par_names"] = [f"beta[{i+1}]" for i in range(ncoef)] + ["sigma","y_corr"]

# construct configuration for cross-validation
cv_config["method"] = cv_method
cv_config["block_length"] = cv_bl
cv_config["training_period"] = "1961:1990"

# construct configuration for Stan fit (Stan-code and data are passed separately)
stan_config["num_chains"] = num_chains
stan_config["num_samples"] = num_samples
stan_config["num_warmup"] = num_warmup
stan_config["save_warmup"] = save_warmup

# fit configurations passed to run_model()
fit_config = {} # basic lookup dictionary for stuff
fit_config["nstart"] = nstart # number of processed start years
fit_config["nlead"] = nlead # number of processed lead times
fit_config["nens"] = nens
fit_config["variable"] = variable
fit_config["ncores"] = ncores # number of cores for multicore processing
fit_config["anom_flag"] = anom_flag
fit_config["standardize"] = standardize
fit_config["fit_dir"] = Path(f"Predictions/")
fit_config["param_dir"] = Path(f"Model_fits")
fit_config["param_file"] = fit_config["param_dir"]/f"{mod_name}_q{100*q_level:.0f}_estimated_parameters.nc"
fit_config["prediction_method"] = pred_method
fit_config["save_fits"] = False
fit_config["q_level"] = q_level
fit_config["fit_monthly"] = fit_monthly

# file naming configuration
file_config = {}
file_config["mod_name"] = mod_name
file_config["output_dir"] = fit_config["fit_dir"]
file_config["param_dir"] = fit_config["param_dir"]
file_config["cv_method"] = cv_method
file_config["file_tag"] = file_tag
file_config["variable"] = variable
file_config["q_level"] = q_level

########################
# loop over grid cells
########################

# create datasets
if new_experiment==True:
    init_output_ds(ds_pred, ds_obs, cv_iter_valid, variable, q_level, file_config)
    create_parameter_file(fit_config["param_file"], ds_pred, cv_start_years, n_parameters=len(model_config["par_names"]))

# adjust fit and model configurations to quantile
for icell in tqdm(range(cell_min,cell_max)):

    # select grid cell data
    fit_config["icell"] = icell
    ilon = lon_i_grid[icell]
    ilat = lat_i_grid[icell]
    data = prepare_gridcell_data(ds_pred,ds_obs,ilon=ilon,ilat=ilat,q_level=q_level)
    
    ##########################
    # Calculate cross-validation
    ##########################

    ncores = 14
    
    # multicore processing of reference models
    CV_folds = Parallel(n_jobs=ncores)(
        delayed(fit_cv_iteration)(
            cv_idx=i,
            model=UBQR,
            data=data,
            fit_config=fit_config,
            cv_config=cv_config,
            model_config=model_config,
            stan_config=stan_config
            )
        for i in cv_iter_valid
    )

    # store all score values
    preds_cal = np.zeros((len(cv_iter_valid), decadal_len))
    preds_clim = np.zeros((len(cv_iter_valid),decadal_len))
    preds_raw = np.zeros((len(cv_iter_valid),decadal_len)) 
    obs_veri = np.zeros((len(cv_iter_valid),decadal_len))
    
    for i in range(len(cv_iter_valid)):
        preds_cal[i,:] = CV_folds[i]["fc_cal"]
        preds_clim[i,:] = CV_folds[i]["fc_clim"]
        preds_raw[i,:] = CV_folds[i]["fc_raw"]
        obs_veri[i,:] = CV_folds[i]["obs_veri"]

    ########################
    # write output to files
    ########################
    
    for i in range(len(cv_iter_valid)):
        write_parameter_set(fit_config["param_file"], ilat, ilon, i, CV_folds[i]["param_fit"])

    output_gc = {
        "fc_cal": preds_cal,
        "fc_raw": preds_raw,
        "fc_clim": preds_clim,
        "obs":obs_veri
    }
    write_output(output_gc, write_obs=create_obsfile, ilon= ilon,ilat= ilat, file_config=file_config)