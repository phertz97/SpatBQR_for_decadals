'''
SBQR_utils.py

Author: Philipp Ertz, pertz@uni-bonn.de
Created: 2026-05-13
Project: Coming Decade, Ex2Use

Small helper functions for SpatBQR experiments.
'''

__author__ = "Philipp Ertz"
__version__ = "1.1.0"
__all__ = [
    "shift_lon",
    "get_absolute_time",
    "smooth_field"
]

import numpy as np
import xarray as xr
import pandas as pd
from datetime import timedelta

def get_absolute_time(ds, init_coord='start_year', time_coord='time', month=7):
    """
    Assume:
      - ds[time_coord] is a 1D Integer-Array: 0..N, with 0 = 1. July of Init-year,
        1 = 2. July, ..., 30 = 31. July, 31 = 1. July of the next init year, etc.
      - ds has a Coordinate 'init' containing years (e.g. 2000,2001,...)
    Adds:
      - ds['time_absolute'] with dims ('init','time') -> np.datetime64
      - ds['elapsed_days'] with dims ('init','time') -> int (Days since 1. November init)

    Disclaimer:
      - currently not available for February
    """
    # parameters
    inits = ds[init_coord].values
    time_rel = ds[time_coord].values

    MONTH_DAYS = len(pd.date_range(f"{inits[0]}-{month}-01", f"{inits[0]}-{month+1}-01" )) - 1

    # prepare output arrays
    abs_times = np.empty((len(inits), len(time_rel)), dtype='datetime64[ns]')
    elapsed = np.empty((len(inits), len(time_rel)), dtype=np.int32)

    for i, init_year in enumerate(inits):
        # reference date: 1. November of init year
        ref = pd.Timestamp(f"{int(init_year)}-11-01")

        for j, t in enumerate(time_rel):
            # calculate year and day-in-July following continuous July days count
            year_offset = (int(t)) // MONTH_DAYS
            day_in_month = ((int(t)) % MONTH_DAYS) + 1

            date = pd.Timestamp(f"{int(init_year)+1 + year_offset}-07-{day_in_month:02d}")
            abs_times[i, j] = np.datetime64(date)
            elapsed[i, j] = (date - ref).days  # 0-based: 0 = 1.Juli init

    # assign coords in dataset
    ds = ds.copy()
    ds = ds.assign_coords(
        time_absolute=( (init_coord, time_coord), abs_times ),
        elapsed_days=( (init_coord, time_coord), elapsed )
    )

    # set attributes
    ds['time_absolute'].attrs = {
        'long_name': 'absolute time corresponding to month-only time index',
        'standard_name': 'time',
        'axis': 'T'
    }
    ds['elapsed_days'].attrs = {
        'long_name': 'days since 1 November of initialization year',
        'units': 'days',
    }

    return ds


def shift_lon(ds: xr.Dataset, lon_name: str="lon") -> xr.Dataset:
    """Shift longitudes from 0-360 to -180-180 while keeping lon attributes."""
    # copy old coordinate + attributes
    lon = ds[lon_name]
    lon_attrs = lon.attrs.copy()

    # calculate new longitude
    new_lon = ((lon + 180) % 360) - 180
    new_lon.attrs = lon_attrs  # use old attributes

    # insert new coordinate and sort data set
    ds = ds.assign_coords({lon_name: new_lon})
    ds = ds.sortby(lon_name)
    
    return ds


def smooth_field(field, ix, iy):
    """Smooth a 2D-field by averaging over a 3x3 grid-cell neighborhood."""
    nx,ny = field.shape
    x_ind = slice(ix-1,ix+2)
    y_ind = slice(iy-1,iy+2)
    
    if ix ==0:
        x_ind = slice(ix,ix+2)
    if iy ==  0:
        y_ind = slice(iy,iy+2)
    if ix == nx-1:
        x_ind = slice(ix-1,nx)
    if iy == ny-1:
        y_ind = slice(iy-1,ny)
    if iy>=ny or ix>=nx:
        return(np.nan)
    return(field[x_ind,y_ind].mean())