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
from tqdm import tqdm
import os
import shutil
from pathlib import Path
from joblib import Parallel, delayed
import logging

# functions
from src.file_handling import read_data, init_output_ds, write_output, create_parameter_file, write_parameter_set
from src.data_preparation import get_grid_information, prepare_gridcell_data, prepare_model_df
from src.cross_validation import prepare_cv, get_valid_cv_iterations
from src.UnivBQR_processing import calc_anomalies, fit_cv_iteration

# deactivate Stan logging in console
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# -----------------------------------------------------------------------------
# Meta-configurations
# -----------------------------------------------------------------------------

new_experiment = True # whether to start a new experiment or continue a past one
create_obsfile = True # whether you want to create a new observation file
cell_min = 0
cell_max = 10
ncores = 6 # number of cores for parallel processing

# -----------------------------------------------------------------------------
# data-related configurations
# -----------------------------------------------------------------------------

model_name = "UnivBQR"
variable = "tasmax"
q_level = 0.5
cv_method = "ferro" # "oos" or "petal"
fit_monthly = True # whether to pool all days of one month
incl_mean = True # whether to use the ensemble mean predictor
trend_model = False # whether to include a linear start year dependency
anom_flag = True # whether to use anomalies for model evaluation

# -----------------------------------------------------------------------------
# Stan related configuration
# -----------------------------------------------------------------------------

# file path to model code
mod_path = "models/UnivBQR.stan"

# overrides default values
num_chains = 1
num_samples = 150
num_warmup = 100
save_warmup = False

# build stan model
UBQR = CmdStanModel(stan_file=mod_path)

# polynomial degree(s)
nday_per_month = 31
pol_degr = 3
trend_degr = 0
if trend_model==False:
    trend_degr=0

# parse model parameter configuration
ncoef_per_pred = (pol_degr+1)*(trend_degr + 1)
ncoef = ncoef_per_pred * (1 + incl_mean)
print(f"Fitting {model_name} with {ncoef} coefficients...")

# where to store the fit results
out_dir = Path(f"results/")
fit_dir = out_dir/f"{model_name}/q{q_level*100:.0f}/predictions/"
param_dir = out_dir/f"{model_name}/q{q_level*100:.0f}/model_fits/"
fit_dir.mkdir(parents=True, exist_ok=True)
param_dir.mkdir(parents=True, exist_ok=True)
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""

# -----------------------------------------------------------------------------
# Cross-validation related configuration
# -----------------------------------------------------------------------------

# prepare cross-validation
train_period = "1961:1990" # only required for cv-method 'oos'
cv_bl = 10
cv_config = {
    "training_period":train_period,
    "method":cv_method,
    "block_length": cv_bl
}

# -----------------------------------------------------------------------------
# read observation data
# -----------------------------------------------------------------------------

observation_file = f"data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc"
prediction_file = f"data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc"

ds_pred, ds_obs = read_data(prediction_file, observation_file)

# Parse grid information
grid_config = get_grid_information(ds_pred)
if cell_max > grid_config["ncell"]:
    cell_max=grid_config["ncell"]
lon_i_grid = grid_config["lon_i_grid"]
lat_i_grid = grid_config["lat_i_grid"]
cell_idx = grid_config["cell_idx"]

df = prepare_model_df(
    ds_pred,
    ds_obs,
    spatial_preds=None,
    q_level=q_level,
    fit_monthly=fit_monthly
)
    
# -----------------------------------------------------------------------------
# collect fit meta parameters
# -----------------------------------------------------------------------------

# construct start year vectors
init = ds_pred.start_year.values
init_long = np.repeat(init,len(ds_pred.time))
init_norm = (init_long - init.mean())/(init.max() - init.min())
ndata_per_cell = len(init_long)

# obtain lead year values
lead_year = ds_pred.lead_year.isel(ensemble=0).values.flatten() +1
obs_year = init_long + lead_year

# find valid time CV-folds
cv_start_years = get_valid_cv_iterations(init_long, obs_year, **cv_config)

# -----------------------------------------------------------------------------
# Collect final configurations
# -----------------------------------------------------------------------------

# construct model configuration
model_config = {
    "model_name": model_name,
    "pol_degr": pol_degr,
    "trend_model": trend_model,
    "incl_mean": incl_mean,
    "q_level": q_level, 
    "par_names": [f"beta[{i+1}]" for i in range(ncoef)] + ["sigma","y_corr"]
}

# construct configuration for Stan fit (Stan-code and data are passed separately)
stan_config = {
    "num_chains":num_chains,
    "num_samples": num_samples,
    "num_warmup": num_warmup,
    "save_warmup": save_warmup
}

# fit configurations passed to run_model()
fit_config = {
    "variable": variable,
    "anom_flag" : anom_flag,
    "fit_dir": fit_dir,
    "param_dir":  param_dir,
    "param_file": param_dir/f"{model_name}_q{100*q_level:.0f}_estimated_parameters.nc",
    "q_level":q_level,
    "fit_monthly":fit_monthly
} 

# file naming configuration
file_config = {
    "model_name": model_name,
    "output_dir": Path("results/"),
    "param_dir": param_dir,
    "cv_method": cv_method,
    "file_tag": file_tag,
    "variable": variable,
    "q_level": q_level
}

########################
# loop over grid cells
########################

# create datasets
if new_experiment==True:
    init_output_ds(ds_pred, ds_obs, cv_start_years, variable, q_level, file_config)
    create_parameter_file(fit_config["param_file"], ds_pred, cv_start_years, n_parameters=len(model_config["par_names"]))

# adjust fit and model configurations to quantile
for icell in tqdm(range(cell_min,cell_max)):

    # select grid cell data
    data = df[df.group==icell+1]
    
    ##########################
    # Calculate cross-validation
    ##########################

    os.makedirs("tmp",exist_ok=True)
    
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
        for i in cv_start_years
    )

    shutil.rmtree("tmp")

    # store all score values
    preds_cal = np.zeros((len(cv_start_years), len(ds_pred.time)))
    preds_clim = np.zeros((len(cv_start_years), len(ds_pred.time)))
    preds_raw = np.zeros((len(cv_start_years), len(ds_pred.time))) 
    obs_veri = np.zeros((len(cv_start_years), len(ds_pred.time)))
    
    for i in range(len(cv_start_years)):
        preds_cal[i,:] = CV_folds[i]["fc_cal"]
        preds_clim[i,:] = CV_folds[i]["fc_clim"]
        preds_raw[i,:] = CV_folds[i]["fc_raw"]
        obs_veri[i,:] = CV_folds[i]["obs_veri"]

    ########################
    # write output to files
    ########################
    
    ilon = lon_i_grid[icell]
    ilat = lat_i_grid[icell]
    
    for i in range(len(cv_start_years)):
        write_parameter_set(fit_config["param_file"], ilat, ilon, i, CV_folds[i]["param_fit"])

    output_gc = {
        "fc_cal": preds_cal,
        "fc_raw": preds_raw,
        "fc_clim": preds_clim,
        "obs":obs_veri
    }
    write_output(output_gc, write_obs=create_obsfile, ilon= ilon,ilat= ilat, file_config=file_config)

# remove compiled stan model
os.remove("models/UnivBQR")                