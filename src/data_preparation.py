'''
data_preparation.py

Prepares a pd.DataFrame with all necessary information needed for fitting SpatBQR, UnivBQR, PooledBQR and DeFoReSt.

Settings:
- variable
- q_level
- fit_monthly
'''

#~~~~~~~~~~~~~~~~~~~~~~
# Load libraries
#~~~~~~~~~~~~~~~~~~~~~~

# standard libraries
import os
from tqdm import tqdm

# third part imports
import numpy as np
import pandas as pd
import xarray as xr

# specific functions
from src.SBQR_utils import shift_lon, get_absolute_time, smooth_field
from src.file_handling import read_data, crop_ds

# -----------------------------------------------------------------------------
# Parse grid information
# -----------------------------------------------------------------------------

def get_grid_information(ds_pred):
    '''
    Returns:
    --------
    out: dict containing
        ncell: int number of cells
        nlon: int number of longitude values
        nlat: int number of latitude values
        lon_grid: np.array[NLON,NLAT] longitude values on 2D grid
        lat_grid: np.array[NLON,NLAT] latitude values on 2D grid
        lon_i_grid: np.array[NLON,NLAT] longitude index grid
        lat_i_grid: np.array[NLON, NLAT] latitude index grid
        cell_idx: np.array[NLON,NLAT]
    '''
    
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

    out = {
        "ncell":ncell,
        "nlon": nlon,
        "nlat": nlat,
        "lon_grid": lon_grid,
        "lat_grid": lat_grid,
        "lon_i_grid": lon_i_grid,
        "lat_i_grid": lat_i_grid,
        "cell_idx": cell_idx
    }

    return(out)

#------------------------------------------------------------------------------
# Data manipulation for model pipeline
#------------------------------------------------------------------------------

def monthly_quantile(da, q_level, nday_per_month=31):

    axis = da.get_axis_num("time")
    L = da.sizes["time"] // nday_per_month * nday_per_month
    
    da_trim = da.isel({"time": slice(L)})

    # find new shape
    new_shape = list(da_trim.shape)
    new_shape[axis] = L // nday_per_month
    new_shape.insert(axis + 1, nday_per_month)

    # reshape data
    data = da_trim.data.reshape(new_shape)
    da_blocked = xr.DataArray(
        data,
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

    return raw_quantile

def prepare_gridcell_data(
        ds_pred,
        ds_obs,
        ilon, 
        ilat,
        q_level:float,
        fit_monthly:bool=True,
        nday_per_month:int=31,
        igroup:int=1,
        spatial_preds:dict=None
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
    
    #--------------------------------------------------------------------------
    # prepare data frame
    #--------------------------------------------------------------------------
    
    data = pd.DataFrame()
    ens_mean = ts_fc[variable].mean(dim="ensemble")
    if fit_monthly==True:
        da_coarse = ens_mean.copy().coarsen({"time":nday_per_month}).mean()
        data_input = np.repeat(da_coarse.data, nday_per_month, axis=ens_mean.get_axis_num("time"))
        ens_mean = ens_mean.isel({"time": slice(data_input.shape[ens_mean.get_axis_num("time")])}).copy(data=data_input)
        raw_quantile = monthly_quantile(ts_fc[variable], q_level, nday_per_month)
    else:
        raw_quantile = ts_fc[variable].quantile(q_level,dim="ensemble")

    
    data["ens_mean"] = ens_mean.values.flatten()
    data["raw_quantile"] = raw_quantile.values.flatten()
    data["lead_year"] = ds_pred.lead_year.isel(ensemble=0).values.flatten().astype("int") + 1
    
    # prepare time axes
    sy_mat = np.tile(init,(decadal_len,1)).T
    data["start_year"] = sy_mat.flatten()
    data["obs_year"] = data["start_year"] + data["lead_year"]
    #data["t"] = (data["start_year"] - int(init.mean()))/(init.max() - init.min())
    ndata_per_cell = data.shape[0]
    data["group"] = np.repeat(igroup, ndata_per_cell)

    # Prepare spatial covariates
    if spatial_preds is not None:
        for k in spatial_preds.keys():
            data[k] = np.repeat(spatial_preds[k][ilon, ilat], ndata_per_cell)
    
    # prepare observation matrix
    ymat = np.zeros_like(ds_pred.lead_year.isel(ensemble=0).values, dtype="float64") #[NSTART,DECADAL_LEN]
    for sy in range(nstart):
        start = str(ds_pred.start_year.values.min()+sy+1)
        end = str(ds_pred.start_year.values.min()+sy+nlead)
        ymat[sy,:] = ts_obs.sel(time=slice(start,end))[variable].values
    y_obs = ymat.flatten()
    data["y"] = y_obs

    return data

# -----------------------------------------------------------------------------
# Prepare joint data frame for all grid cells
# -----------------------------------------------------------------------------

def prepare_model_df(
        ds_pred:xr.Dataset,
        ds_obs:xr.Dataset,
        spatial_preds:dict,
        q_level:float,
        fit_monthly:bool=True,
        nday_per_month:int=31
    ) -> pd.DataFrame:
    
    # -----------------------------------------------------------------------------
    # Parse grid information
    # -----------------------------------------------------------------------------
    
    grid_config = get_grid_information(ds_pred)
    cell_idx = grid_config["cell_idx"]
    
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
        
    # -----------------------------------------------------------------------------
    # Collect predictor data
    # -----------------------------------------------------------------------------

    ncell = grid_config["ncell"]
    lat_grid = grid_config["lat_grid"]
    i_group = list(range(ncell))
    
    dfs = []
    # Collect predictor data for training locations
    lon_i_grid = grid_config["lon_i_grid"]
    lat_i_grid = grid_config["lat_i_grid"]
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

    return(df)