'''
Performs the spatial interpolation for SpatBQR, looped over all cv-iterations
and all spatial subsets.

Author: Philipp Ertz

Settings:
- model_name
- exp_name
- q_level 
- subset 0-5
- fit_monthly True/False
- cv_method "ferro", "oos", "bayes"

Kriging settings:
- sample True/False
'''
# ---------------
# Load libraries
# ---------------

# technical packages
from tqdm import tqdm
import os
from pathlib import Path

# import modules
import numpy as np
import pandas as pd

# specific functions for SBQR
from src.file_handling import read_data
from src.cross_validation import get_valid_cv_iterations
from src.data_preparation import get_grid_information
from src.SBQR_kriging_functions import krig_parameter, haversine_distance, draw_cond_GRF_it

#------------------------------------------------------------------------------
# Experiment run configurations
#------------------------------------------------------------------------------

model_name = "SpatBQR"
variable = "tasmax"
q_level = 0.75
subset = 0 # select from 0-5
cv_method = "ferro" # chose from 'ferro', 'oos', 'bayes'
start_idx = 0
end_idx = 41
fit_monthly = True # whether to pool all days of one month
exp_name = "ferro" # run name that appears in the file name

# Cross validation related configuration
ncell_train = 110
cv_bl = 10
train_period = "1961:1990"
cv_config = {
    "training_period":train_period,
    "method":cv_method,
    "block_length": cv_bl
}

# kriging related configs
sample = False

# number of warmup iterations (by quantile)
nwarmup = {
    0.75:200,
    0.50:200,
    0.99:200
}

# paths for output
out_dir = Path("results/")
fit_dir = out_dir/f"SpatBQR/q{q_level*100:.0f}/model_fits/"
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""

# -----------------------------------------------------------------------------
# Read grid data
# -----------------------------------------------------------------------------

# filenames for predictions and observations
prediction_file = "./data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc" # only europe
observation_file = "./data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc" # is global



# Read prediction/observation files
ds_pred, ds_obs = read_data(prediction_file, observation_file)
grid_config = get_grid_information(ds_pred)
ncell = grid_config["ncell"]
lon_grid = grid_config["lon_grid"]
lat_grid = grid_config["lat_grid"]

# -----------------------------------------------------------------------------
# Select spatial subset
# -----------------------------------------------------------------------------

np.random.seed(1960)
CV_train = np.random.choice(ncell,ncell, replace=False).reshape(ncell_train, int(ncell/ncell_train))

# select spatial subset
icell_train = CV_train.copy()[:,subset]
icell_train.sort()
icell_veri = np.setdiff1d(np.arange(ncell), icell_train)

# coordinates for training grid cells
lon_train = lon_grid.flatten()[icell_train]
lat_train = lat_grid.flatten()[icell_train]
coords = np.column_stack((lon_train,lat_train))

# coordinates for interpoalated grid cells
lon_veri = lon_grid.flatten()[icell_veri]
lat_veri = lat_grid.flatten()[icell_veri]
coords_veri = np.column_stack((lon_veri,lat_veri))

# -----------------------------------------------------------------------------
# Perform temporal cross-validation
# -----------------------------------------------------------------------------

# construct start year vectors
init = ds_pred.start_year.values
init_long = np.repeat(init,len(ds_pred.time))
nstart = len(init)

# construct lead time polynomials
lead_year = ds_pred.lead_year.isel(ensemble=0).values.flatten() +1
obs_year = init_long + lead_year

# find calid time CV-folds
cv_start_years = get_valid_cv_iterations(init_long, obs_year, **cv_config)

# -----------------------------------------------------------------------------
# Perform cross-validation over hindcast start years
# -----------------------------------------------------------------------------

for cv_idx in cv_start_years:

    # load fit
    fit_file = fit_dir/f"{model_name}_{exp_name}_fit_q{q_level*100:.0f}_tasmax_subset_{subset+1}_sy_{cv_idx}{file_tag}.csv"
    fit = pd.read_csv(fit_file)[nwarmup[q_level]:].reset_index(drop=True)

    df_interpolated = krig_parameter(
        fit,
        [
            "a2_field"
        ],
        coords, 
        coords_veri,
        idx_train=icell_train,
        sample = sample
    )

    file_name = fit_dir/f"{model_name}_{exp_name}_fit_q{q_level*100:.0f}_tasmax_subset_{subset+1}_sy_{cv_idx}{file_tag}_kriged.csv"
    df_interpolated.to_csv(file_name, index=False)