'''
file_handling.py

Author: Philipp Ertz, pertz@uni-bonn.de
Created: 2026-05-13
Last edited: 2026-09-17
Project: Coming Decade, Ex2Use

Functions for reading and writing data for SpatBQR and UnivBQR experiments.
'''

__all__ = [
    "read_data",
    "crop_ds",
    "prepare_gridcell_data",
    "init_output_ds",
    "write_output",
    "create_parameter_file",
    "write_parameter_set"
    ]

__version__ = "2.0.0"

# maths and data analysis
import numpy as np
import pandas as pd
import scipy as scp
import xarray as xr
import netCDF4 as nc
import os

from src.SBQR_utils import shift_lon, get_absolute_time

#------------------------------------------------------------------------------
# Read data
#------------------------------------------------------------------------------

def read_data(filename_fc, filename_obs):

    # open data sets
    ds_obs = xr.open_dataset(filename_obs)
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

def crop_ds(ds, ds_crop):
    # Retrieve lon-lat box from mask file
    lonmin = ds_crop.lon.min()
    lonmax = ds_crop.lon.max()
    latmin = ds_crop.lat.min()
    latmax = ds_crop.lat.max() + 0.00001 # correction necessary for selecting the whole slice
    
    # Shift longitude coordinate of global files
    if lonmin<0 or lonmax<0:
        ds_out = shift_lon(ds)
    
    # Select box in global files
    ds_out = ds_out.sel(lon=slice(lonmin,lonmax), lat=slice(latmin,latmax))
    
    # Check dimensions    
    if ds_out.lon.shape != ds_crop.lon.shape:
        raise ValueError("Longitude vectors do not match. Please verify input.")
    
    if ds_out.lat.shape != ds_crop.lat.shape:
        raise ValueError("Latitude vectors do not match. Please verify input.")

    return ds_out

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

#------------------------------------------------------------------------------
# Write data
#------------------------------------------------------------------------------

def create_nc(
        ds_pred: xr.Dataset,
        cv_iter:list
    ):
    """
    Function to create a single ouput netCDF for storing calibrated quantile
    predictions.
    """

    # create dataset to store results (one for each quantile, to save RAM)
    ds_out = xr.Dataset(
        coords = { 
            "init": ds_pred.start_year.values[cv_iter], 
            "time": ds_pred.time.values,
            "lat":ds_pred.lat.values,
            "lon":ds_pred.lon.values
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

    return ds_out

def create_DataArray(
        variable:str,
        q_level:float,
        cv_iter:list,
        ds_pred:xr.Dataset,
        is_obs:bool=False,
    ) -> xr.DataArray:
    '''
    Initialize xr.DataArray for storing quantile predictions.
    '''
    
    if is_obs==True:
        varname = f"{variable}"
    else:
        varname = f"{variable}_q{str(int(q_level*100)).zfill(2)}" # e.g. tasmax_q01 -tasmax_q99
    
    q_field = xr.DataArray(
        np.full((        
            len(cv_iter), # init
            len(ds_pred.time),
            len(ds_pred.lat), # lat
            len(ds_pred.lon), #lon
        ), np.nan),
        coords = { 
            "init": ds_pred.start_year.values[cv_iter], 
            "time": ds_pred.time.values,
            "lat":ds_pred.lat.values,
            "lon":ds_pred.lon.values
        },
        dims =  (
            "init", 
            "time", 
            "lat",
            "lon"),
        name = varname     
    )

    return q_field


def init_output_ds(
        ds_pred: xr.Dataset,
        ds_obs: xr.Dataset,
        cv_iter:list,
        variable:str,
        q_level:float,
        file_config: dict()
    ) -> xr.Dataset:
    """
    Subroutine to create the 4 initial netcdf files for storing observations, 
    climatology prediciton, raw prediction and calibrated prediction. 
    Only use for UnivBQR script.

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
        raise ValueError("Missing mod_name in file_config.")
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
    ds_out = create_nc(ds_pred,cv_iter)
    
    # create spatial data set for raw forecast, observations and climatology forecast
    ds_raw = ds_out.copy()
    ds_obs_out = ds_out.copy()
    ds_clim = ds_out.copy()
    
    # initialize prediction array for storing
    q_pred_field = create_DataArray(variable, q_level, cv_iter, ds_pred)
    raw_pred_field = q_pred_field.copy()
    clim_field = q_pred_field.copy()
    obs_field = create_DataArray(variable, q_level, cv_iter, ds_pred, is_obs=True)

    ## assign empty arrays to datasets
    varname = q_pred_field.name
    obsname = obs_field.name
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
    fit_dir = output_dir/f"{mod_name}"/f"q{q_level*100:.0f}"/"predictions"
    raw_dir = output_dir/"Raw"/f"q{q_level*100:.0f}"/"predictions"
    clim_dir = output_dir/"Clim"/f"q{q_level*100:.0f}"/"predictions"
    obs_dir = output_dir/"Obs"
    fit_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    clim_dir.mkdir(parents=True, exist_ok=True)
    obs_dir.mkdir(parents=True, exist_ok=True)

    # filenames
    filename_fc_cal = fit_dir/f"{mod_name}_{cv_method}_predictions_q{q_level*100:.0f}.nc"
    filename_fc_raw = raw_dir/f"raw_{cv_method}_predictions_q{q_level*100:.0f}{file_tag}.nc"
    filename_fc_clim = clim_dir/f"climatology_{cv_method}_predictions_q{q_level*100:.0f}{file_tag}.nc"
    filename_obs = obs_dir/f"observations_{cv_method}{file_tag}.nc"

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
    Writes the calibrated output for one grid cell to the specified files.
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
    
    # directories
    fit_dir = output_dir/f"{mod_name}"/f"q{q_level*100:.0f}"/"predictions"
    raw_dir = output_dir/"Raw"/f"q{q_level*100:.0f}"/"predictions"
    clim_dir = output_dir/"Clim"/f"q{q_level*100:.0f}"/"predictions"
    obs_dir = output_dir/"Obs"
    
    # filenames
    filename_fc_cal = fit_dir/f"{mod_name}_{cv_method}_predictions_q{q_level*100:.0f}.nc"
    filename_fc_raw = raw_dir/f"raw_{cv_method}_predictions_q{q_level*100:.0f}{file_tag}.nc"
    filename_fc_clim = clim_dir/f"climatology_{cv_method}_predictions_q{q_level*100:.0f}{file_tag}.nc"
    filename_obs = obs_dir/f"observations_{cv_method}{file_tag}.nc"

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

# -----------------------------------------------------------------------------
# Write UnivBQR model fits to netCDF
# -----------------------------------------------------------------------------

def create_parameter_file(
    output_file,
    reference_ds,
    cv_start_years,
    n_parameters=18,
    dtype="f4",
):
    """
    Creates a NetCDF for UnivBQR parameters.

    Parameters
    ----------
    output_file : str
        output_file.
    reference_ds : netCDF4.Dataset
        Original data set, reference for lat/lon.
    cv_start_years : array-like
        list of CV start years.
    n_parameters : int
        number of model-parameters.
    """

    ds = nc.Dataset(output_file, "w")

    # Dimensions
    ds.createDimension("lat", len(reference_ds.variables["lat"]))
    ds.createDimension("lon", len(reference_ds.variables["lon"]))
    ds.createDimension("cv", len(cv_start_years))

    # Coordinates
    lat = ds.createVariable("lat", "f4", ("lat",))
    lon = ds.createVariable("lon", "f4", ("lon",))
    cv = ds.createVariable("cv", "i4", ("cv",))

    lat[:] = reference_ds.variables["lat"][:]
    lon[:] = reference_ds.variables["lon"][:]
    cv[:] = np.asarray(cv_start_years)

    lat.units = getattr(reference_ds.variables["lat"], "units", "")
    lon.units = getattr(reference_ds.variables["lon"], "units", "")

    cv.long_name = "Cross-validation start year"

    # Coefficients
    for i in range(n_parameters):
        var = ds.createVariable(
            f"coef_{i+1:02d}",
            dtype,
            ("cv", "lat", "lon"),
            zlib=True,
            complevel=4,
            fill_value=np.nan,
        )

        var.long_name = f"Model coefficient {i+1}"

    ds.close()

def write_parameter_set(
    output_file,
    lat_index,
    lon_index,
    cv_index,
    parameters,
):
    """
    Writes one set of (UnivBQR) parameters for one grid point.

    Parameters
    ----------
    output_file : str
    lat_index : int
    lon_index : int
    cv_index : int
        Index of CV-Iteration.
    parameters : array-like
        Length = number of model parameters.
    """

    ds = nc.Dataset(output_file, "a")

    for i, value in enumerate(parameters):
        ds.variables[f"coef_{i+1:02d}"][cv_index, lat_index, lon_index] = value

    ds.close()