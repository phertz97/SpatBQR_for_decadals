'''
Functions for Bayesian QR data preparation, model fitting with Stan in parallel and simple verification. 
This version uses cmdstanpy instead of pystan (2.0.0) and implements a gridcell-wise processing (3.0.0). The file structure was cleaned up (3.0.1).
'''

__all__ = [
    "read_data",
    "init_output_ds",
    "write_output",
    ]

__version__ = "3.0.1"

# maths and data analysis
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc

# technical packages: time handling, file tree handling
import time
#from tqdm import tqdm
#import shutil
import os
from pathlib import Path
import io

# custom functions
from utils import get_absolute_time, shift_lon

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
    os.makedirs(output_dir/f"q{q_level:.2f}/{mod_name}", exist_ok=True)
    os.makedirs(output_dir/f"q{q_level:.2f}/Raw", exist_ok=True)
    os.makedirs(output_dir/f"Obs", exist_ok=True)
    os.makedirs(output_dir/f"q{q_level:.2f}/Clim", exist_ok=True)

    # filenames
    filename_fc_cal = output_dir/f"q{q_level:.2f}/{mod_name}/{mod_name}_{cv_method}_predictions_q{q_level:.2f}.nc"
    filename_fc_raw = output_dir/f"q{q_level:.2f}/Raw/raw_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_fc_clim = output_dir/f"q{q_level:.2f}/Clim/climatology_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_obs = output_dir/f"Obs/observations_{cv_method}{file_tag}.nc"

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
    filename_fc_cal = output_dir/f"q{q_level:.2f}/{mod_name}/{mod_name}_{cv_method}_predictions_q{q_level:.2f}.nc"
    filename_fc_raw = output_dir/f"q{q_level:.2f}/Raw/raw_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_fc_clim = output_dir/f"q{q_level:.2f}/Clim/climatology_{cv_method}_predictions_q{q_level:.2f}{file_tag}.nc"
    filename_obs = output_dir/f"Obs/observations_{cv_method}{file_tag}.nc"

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

###########################
# Write model fit to ncdf
###########################

def create_parameter_file(
    output_file,
    reference_ds,
    cv_start_years,
    n_parameters=18,
    dtype="f4",
):
    """
    Creates a NetCDF for Model parameters.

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
    Writes one set of parameters for one grid point.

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