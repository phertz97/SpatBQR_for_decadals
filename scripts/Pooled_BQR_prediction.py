'''
Performs the prediction over all CV-iterations for Pooled BQR, 
for the quantile and subset as specified below.

Settings:
- subset: spatial fold to use
- cv_method
- fit_monthly
- incl_mean
- exp_name

Further possible changes if desired:
- stan_file
- out_dir

Sampler configurations:
- num_chains
- num_samples
- num_warmup
- save_warmup

CV_configurations
- cv_bl: block length for methods 'ferro' and 'bayes'
'''

#~~~~~~~~~~~~~~~~~~~~~~
# Load libraries
#~~~~~~~~~~~~~~~~~~~~~~

# standard libraries
import os
from tqdm import tqdm
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# model specific functions
from src.SBQR_utils import shift_lon, get_absolute_time, smooth_field
from src.cross_validation import prepare_cv, get_valid_cv_iterations
from src.file_handling import read_data, crop_ds, prepare_gridcell_data, create_nc, create_DataArray, init_output_ds
from src.SBQR_functions import prepare_pred_matrix, predict_model, predict_start_year

#------------------------------------------------------------------------------
# Experiment run configurations
#------------------------------------------------------------------------------

model_name = "Pooled_BQR"
variable = "tasmax"
q_level = 0.75
subset = 0 # select from 0-5
cv_method = "ferro" # chose from 'ferro', 'oos', 'bayes'
start_idx = 0
end_idx = 42
fit_monthly = True # whether to pool all days of one month
incl_mean = True # whether to use the ensemble mean predictor
exp_name = "ferro" # run name that appears in the file name

# where to store the fit results
out_dir = Path(f"results/")
fit_dir = out_dir/f"{model_name}/q{q_level*100:.0f}/model_fits/"
pred_dir = out_dir/f"{model_name}/q{q_level*100:.0f}/predictions/"
os.makedirs(pred_dir, exist_ok=True)

# Specify filenames for predictions and observations
prediction_file = "./data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc" # only europe
observation_file = "./data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc" # is global

# Specify filename(s) for further covariate(s)
LSF_file = "./data/sftlf_fx_MPI-ESM1-2-LR_esm-hist_r1i1p1f1_gn.nc" # is global

# Flexible model parameters
ncell_train = 110

# Fixed model parameters
ly_pol_degree = 3
ncoef_per_pred = 4
model_config = {
    "ly_pol_degree": ly_pol_degree,
    "ncoef_per_pred": 4,
    "incl_mean": incl_mean
}

# Experiment configurations
train_period = "1961:1990"
cv_bl = 10
nday_per_month = 31
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""
thin_data = False
num_warmup = 200

cv_config = {
    "training_period":train_period,
    "method":cv_method,
    "block_length": cv_bl
}

# map model name to required input version number for prediction function
version_map = { 
    "Pooled_BQR":"nonspatial",
    "SpatBQR":"v2.1",
    "SpatBQR_GRF_only":"GRF_only"
    
}
pred_version = version_map[model_name]

#------------------------------------------------------------------------------
# Read data
#------------------------------------------------------------------------------

# Read prediction/observation files
ds_pred, ds_obs = read_data(prediction_file, observation_file)

# Parse grid information
lon = ds_pred.lon.values.copy()
lat = ds_pred.lat.values.copy()
grid = np.meshgrid(lat,lon) # grid starts bottom left corner
lon_grid = grid[1]
lat_grid = grid[0]
nlon = len(lon)
nlat = len(lat)
ncell = nlon*nlat

# Lon lat index grid (for indexing)
lon_i = np.arange(nlon)
lat_i = np.arange(nlat)
idx_grid = np.meshgrid(lat_i, lon_i)
lon_i_grid = idx_grid[1].flatten() # latitude increases first
lat_i_grid = idx_grid[0].flatten()

# Cell index
cell_idx = np.arange(ncell).reshape((nlon,nlat))

# Read spatial covariate data (Land-fraction)
ds_lsf = xr.open_dataset(LSF_file)
ds_lsf = crop_ds(ds_lsf, ds_pred)

# Smooth the predictor field for land sea fraction (9 grid cell neighborhood mean)
LSF_field = ds_lsf.copy().sftlf.values
LSF_smooth = np.zeros_like(LSF_field)
for ilon in range(nlon):
    for ilat in range(nlat):
        LSF_smooth[ilat,ilon] = smooth_field(LSF_field,ilat,ilon)

#------------------------------------------------------------------------------
# Align predictions and observations in time
#------------------------------------------------------------------------------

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

#------------------------------------------------------------------------------
# Check data dimensions
#------------------------------------------------------------------------------

# Ensure dimensions [LON, LAT, ENS, START_YEAR, TIME]
ds_pred = ds_pred.transpose("lon", "lat", "ensemble", "start_year", "time")

# Clean up observation data set and ensure dimensions [LON, LAT, TIME]
keep_dims = {"lon", "lat", "time"}
vars_to_keep = [
    v for v, da in ds_obs.data_vars.items()
    if keep_dims.issubset(set(da.dims))
]
ds_obs = ds_obs[vars_to_keep]
ds_obs = ds_obs.transpose("lon", "lat", "time")

#------------------------------------------------------------------------------
# Collect time information for fit
#------------------------------------------------------------------------------

# construct start year vectors
init = ds_pred.start_year.values
init_long = np.repeat(init,len(ds_pred.time))

# construct lead time polynomials
lead_year = ds_pred.lead_year.isel(ensemble=0).values.flatten() +1
obs_year = init_long + lead_year

# find calid time CV-folds
cv_start_years = get_valid_cv_iterations(init_long, obs_year, **cv_config)

# -----------------------------------------------------------------------------
# Select spatial subset
# -----------------------------------------------------------------------------

# prepare spatial cross-validation folds
np.random.seed(1960)
nfold = int(ncell/ncell_train)
CV_train = np.random.choice(ncell,ncell, replace=False)
CV_train = CV_train.reshape(ncell_train, nfold)

# select training and verification grid cells
icell_train = CV_train[:,subset]
icell_train.sort()
icell_veri = np.setdiff1d(np.arange(ncell), icell_train)

# -----------------------------------------------------------------------------
# Collect predictor data
# -----------------------------------------------------------------------------

i_group = list(range(ncell))
spatial_preds = {
    #"lon":lon_grid,
    "lat":lat_grid, 
    "LF":LSF_smooth.T/100
}

dfs = []
# Collect predictor data for training locations
for ic in tqdm(range(ncell)):
    ilon = lon_i_grid[ic]
    ilat = lat_i_grid[ic]
    i_cell = cell_idx[ilon,ilat]
    
    data_gc = prepare_gridcell_data(
        ds_pred, 
        ds_obs, 
        ilon,
        ilat,
        q_level, 
        fit_monthly,
        nday_per_month,
        igroup = i_group.index(i_cell) + 1,
        spatial_preds=spatial_preds
    )
    
    dfs.append(data_gc)
    
df = pd.concat(dfs).reset_index(drop=True)
ndata = df.shape[0]

# -----------------------------------------------------------------------------
# perform actual prediction
# -----------------------------------------------------------------------------

# create dataset to store results
ds_out = create_nc(ds_pred, cv_start_years)

# initialize prediction array for storing
q_pred_field = create_DataArray(variable, q_level, cv_start_years, ds_pred)
varname = f"{variable}_q{str(int(q_level*100)).zfill(2)}" # q01 - q99

for time_cv_idx in tqdm(cv_start_years):
    
    # Read fit data
    fit_file = fit_dir/f"{model_name}_{exp_name}_fit_q{q_level*100:.0f}_tasmax_subset_{subset+1}_sy_{cv_start_years[time_cv_idx]}{file_tag}.csv"
    fit = pd.read_csv(fit_file).loc[num_warmup:].reset_index(drop=True)
    
    # predict CV-folds for training locations
    qpred = predict_start_year(
        fit = fit,
        data_train = df,
        data_pred = df,
        iter = time_cv_idx,
        cv_method = cv_method,
        train_period = train_period,
        block_length = cv_bl,
        q_level = q_level,
        model_config = model_config,
        version = pred_version
    )

    # assign training location predictions
    for ic in range(ncell):
        ilon = lon_i_grid[ic]
        ilat = lat_i_grid[ic]
    
        loc_preds = qpred.iloc[np.where(qpred.group==ic+1)[0]].RQ.values
        q_pred_field[time_cv_idx - min_cv_start_years,:,ilat,ilon] = loc_preds

# save predictions
ds_out[varname] = q_pred_field
ds_out[varname].attrs["units"] = ds_pred[variable].attrs["units"]
long_name_orig = ds_pred[variable].attrs["long_name"]
ds_out[varname].attrs["long_name"] = f"{int(q_level*100)}th percentile of {long_name_orig}"

# Dataset-Attributes
ds_out.attrs.update({
    'Conventions': 'CF-1.8',
    'title': f'{model_name} predictions for the {q_level:.2f}-quantile of {variable}',
    'institution': 'University of Bonn, Institute of Geosciences, Meteorology Section',
    'source': 'Own calculations',
    'history': 'Created ' + xr.coding.times.format_timestamp(pd.Timestamp.now()),
})

ds_out.to_netcdf(pred_dir/f"{model_name}_{exp_name}_training_subset_{subset+1}_predictions_q{q_level*100:.0f}{file_tag}.nc")