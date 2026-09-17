'''
Performs the prediction over all CV-iterations for Pooled BQR, 
for the quantile and subset as specified below.
'''

#########
# Setup
#########

Experiment = "europe"
model_name = "Pooled_BQR" # available: "SBQR", "SBQR_v1.1", "SBQR_v1.2", "SBQR_v2"

# Specify filenames for predictions and observations
prediction_file = f"../Data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_{Experiment}.nc"
observation_file = "../Data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc" # is global

# Specify filename(s) for further covariate(s)
LSF_file = "../Data/sftlf_fx_MPI-ESM1-2-LR_esm-hist_r1i1p1f1_gn.nc" # is global

# Flexible model parameters
q_level = 0.5
train_period = "1961:1990"
cv_method = "ferro"
exp_name = "ferro"
cv_bl = 10
fit_monthly = True
nday_per_month = 31
if fit_monthly==True:
    file_tag = "_monthly"
else: 
    file_tag = ""
thin_data = False # refers to training data
incl_mean = True

# Fixed model parameters
ly_pol_degree = 3
variable = "tasmax"
ncoef = 10 # change, if you include more spatial predictors
model_config = {
    "ly_pol_degree": ly_pol_degree,
    "ncoef_per_pred": 4,
    "incl_mean": incl_mean
}

cv_config = {
    "training_period":train_period,
    "cv_method":cv_method,
    "block_length": cv_bl
}

# map model name to required input version number for prediction function
version_map = { 
    "Pooled_BQR":"nonspatial",
    "SBQR":"v1",
    "SBQR_v1.1":"v1",
    "SBQR_v1.2": "v1.2",
    "SBQR_v2": "v2",
    "SBQR_v2.1": "v2.1"
}
pred_version = version_map[model_name]

#~~~~~~~~~~~~~~~~~~~~~~
# Load libraries
#~~~~~~~~~~~~~~~~~~~~~~

# standard libraries
import os
import sys
import time
from tqdm import tqdm
import numpy as np
import pandas as pd
import xarray as xr
import scipy as scp
import matplotlib.pyplot as plt

# model specific functions
from SBQR_utils import shift_lon, get_absolute_time, smooth_field
from Cross_validation_utils import prepare_cv, get_valid_cv_iterations
from data_processing import read_data, crop_ds, prepare_gridcell_data, create_nc, create_DataArray
from SBQR_functions_without_trend import prepare_pred_matrix, predict_model, predict_start_year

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

nstart = len(ds_pred.start_year.values)
nlead = nlead
decadal_len = len(ds_pred.time) # length of each prediction time series

# construct start year vectors
init = ds_pred.start_year.values
init_long = np.repeat(init,decadal_len)
ndata_per_cell = len(init_long)

# construct lead time polynomials
lead_year = ds_pred.lead_year.isel(ensemble=0).values.flatten() +1
obs_year = init_long + lead_year

# find calid time CV-folds
cv_iter_valid = get_valid_cv_iterations(init_long, obs_year, **cv_config)

for fold_idx in range(1):
    
    #########################
    # Collect predictor data
    #########################
    i_group = list(range(ncell))
    spatial_preds = {
        #"lon":lon_grid,
        "lat":lat_grid, 
        "LF":LSF_smooth/100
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

    ################
    # Data thinning
    ################
    
    # thin training data to match SBQR
    if thin_data==True:
        # thin data_train
        ndata = df.shape[0]
        thin_idx = np.arange(0,ndata,31)
        idx2 = np.arange(15,ndata,31)
        thin_idx = np.concatenate((thin_idx,idx2))
        thin_idx.sort()
        nthin = int(len(thin_idx))

    else:
        thin_idx = np.arange(ndata)
        nthin = ndata
    
    thin_idx_sy = thin_idx[np.where(thin_idx<decadal_len)[0]]
    df_thin = df.copy().iloc[thin_idx].reset_index(drop=True)
    print(f"Data size fitted: {nthin}")
    
    ############################
    # perform actual prediction
    ############################

    """
    Please continue refactor here. Some of the data handling steps can be abbreviated using functions.
    """
    
    # create dataset to store results (one for each quantile, to save RAM)
    ds_out = xr.Dataset(
        coords = { 
            "init": ds_pred.start_year.values[cv_iter_valid], 
            "time": ds_pred.time.values,
            "lat":lat,
            "lon":lon
        }
    )
    # assign lead year coordinate
    ds_out = ds_out.assign_coords(
        lead_year= (
            ("init","time"), 
            ds_pred.isel(ensemble=1).lead_year.values[cv_iter_valid,:] + 1
        )
    )
    ds_out['time'].attrs = {
        'standard_name': 'time',
        'long_name': 'days since initialization, counting only July',
        'units': 'days since initialization',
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
    
    # initialize prediction array for storing
    varname = f"{variable}_q{str(int(q_level*100)).zfill(2)}" # q01 - q99
    obsname = f"{variable}"
    varname_raw = f"{variable}_q{str(int(q_level*100)).zfill(2)}"
    varname_clim = f"{variable}_q{str(int(q_level*100)).zfill(2)}"
    
    q_pred_field = xr.DataArray(
        np.full((        
            len(cv_iter_valid), # init
            decadal_len, # time
            len(lat), # lat
            len(lon), #lon
        ), np.nan),
        coords = { 
            "init": ds_pred.start_year.values[cv_iter_valid], 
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
    
    for istart in tqdm(range(len(cv_iter_valid))):
        
        # Read fit data
        fit_file = f"Model_fits/q{q_level:.2f}/Pooled_BQR/{model_name}_{exp_name}_fit_{q_level:.2f}_tasmax_subset_{fold_idx+1}_sy_{cv_iter_valid[istart]}{file_tag}.csv"
        fit = pd.read_csv(fit_file).reset_index(drop=True)
        
        # predict CV-folds for training locations
        qpred = predict_start_year(
            fit = fit,
            data_train = df_thin,
            data_pred = df,
            iter = cv_iter_valid[istart],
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
            q_pred_field[istart,:,ilat,ilon] = loc_preds
    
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

    os.makedirs(f"Predictions/q{q_level:.2f}/Pooled_BQR/", exist_ok=True)
    ds_out.to_netcdf(f"Predictions/q{q_level:.2f}/Pooled_BQR/{model_name}_{exp_name}_training_subset_{fold_idx+1}_predictions_q{q_level:.2f}{file_tag}.nc")