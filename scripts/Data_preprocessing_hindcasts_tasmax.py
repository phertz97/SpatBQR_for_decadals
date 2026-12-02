'''
Data_prepartion_hindcasts_tasmax_daily.py

1. Prepares an ERA5 observation dataset [NTIME, NLAT, NLON] (cdo -mergetime).
Regridding is performed in a separate step.

2. Prepares a decadal hindcast cube NetCDF [NMEMBER, NSTART, NTIME, NLAT, NLON]
using xarray and CDO.

Careful, script only works if the raw file structure follows CMOR conventions:

Folder structure and file naming ERA5:
<your_directory>/<variable>/<member>/<variable>_day_reanalysis_era5_<member>_<yyyymmdd>-<yyyymmdd>.nc

Folder structure and file naming MPI-ESM-1.2-LR:
<your_directory>/s<yyyy>-<member>/day/<variable>/gn/v20220126/<variable>_day_MPI-ESM1-2-LR_dcppA-hindcast_s<yyyy>-<member>_gn_<yyyymmdd>-<yyyymmdd>.nc

'''

import numpy as np
import xarray as xr
import cdo
import os
import shutil
from pathlib import Path

Cdo = cdo.Cdo()

ERA5_dir = Path("/work/bm1159/XCES/data4xces/reanalysis/reanalysis/ECMWF/IFS/ERA5/day/atmos/")
MPI_ESM_dir = Path("/work/ik1017/CMIP6/data/CMIP6/DCPP/DWD/MPI-ESM1-2-LR/dcppA-hindcast/")

# -----------------------------------------------------------------------------
# Prepare ERA5 observation data for July daily tasmax
# -----------------------------------------------------------------------------


# select July and merge time axis
variable = "tasmax"
y_start = 1960
y_end = 2020

files = [ERA5_dir/f"{variable}/r1i1p1/{variable}_day_reanalysis_era5_r1i1p1_{y}0101-{y}1231.nc" for y in range(y_start,y_end+1)]
outfile = f"./data/{variable}/{variable}_day_reanalysis_era5_{y_start}0101-{y_end}1231_july.nc"
selmonth = " ".join([f"-selmon,7 {f}" for f in files])

Cdo.mergetime(input=selmonth, output=outfile)

# -----------------------------------------------------------------------------
# Prepare MPI-ESM hindcasts for July daily tasmax
# -----------------------------------------------------------------------------

def shift_lon(ds, lon_name="lon"):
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

# settings
variable = "tasmax"
month = 7
start_years = np.arange(1960, 2012)
nlead = 10
nens = 16
model = "MPI-ESM1-2-LR"

# lon-lat-box for Europe
lonmin = -10
lonmax = 45
latmin = 32
latmax = 72

# prepare indices for lead year and ensemble member
lead_years = np.arange(0, nlead)
members = np.arange(nens)

# select July data and lead years 1-10
os.mkdir("tmp")

for sy in start_years:
    for imember in members:
        end_year = sy+nlead
        file = MPI_ESM_dir/f"s{sy}-r{imember}i1p1f1/day/{variable}/gn/v20220126/{variable}_day_MPI-ESM1-2-LR_dcppA-hindcast_s{sy}-r{imember}i1p1f1_gn_{sy}1101-{sy+nlead}1231.nc"
        outfile = f"./tmp/{variable}_{sy+1}_selmon_{month}_r{imember}i2p1.nc"

        if os.path.exists(outfile):
            os.remove(outfile)
        
        # select july
        Cdo.selmon(month,input=f"-selyear,{sy+1}/{sy+nlead} {file}", output=outfile)

# prepare hindcast cube
tasmax_box = [] # collect all data sets
is_initial = True
for sy in start_years:
    tasmax_year = [] # collect all data sets for the same start year
    for imember in members:
        # load data
        file = f"./tmp/{variable}_{sy+1}_selmon_{month}_r{imember}i2p1.nc"
        ds = xr.open_dataset(file)

        # clean data set
        ds = ds.drop_vars(["time_bnds", "lon_bnds", "lat_bnds"]) # not necessary to store in all data sets
        ds = shift_lon(ds)

        # select window    
        ds = ds.sel(lon=slice(lonmin,lonmax), lat=slice(latmin,latmax))

        # prepare lead year variable and time axis
        if is_initial:
            base_time = range((nlead*31))
            is_initial=False
        ds["lead_year"] = (("time"),np.repeat(np.arange(nlead),31).reshape(nlead*31))
        ds = ds.assign_coords(start_year=sy, time=base_time).expand_dims('start_year')
        ds.coords["time"].attrs['long_name'] = "july days since start year"
        ds.coords["time"].attrs['units'] = "# days"

        # add ensemble dimension
        ds = ds.assign_coords(ensemble=imember+1).expand_dims('ensemble')

        # append 
        tasmax_year.append(ds)
    tasmax_sy = xr.concat(tasmax_year, dim="ensemble")
    tasmax_box.append(tasmax_sy)
ds_joint = xr.concat(tasmax_box,dim="start_year")

# store result
ds_joint.to_netcdf(f'./data/{variable}_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc')

# delete processing files
directory = "./tmp/"
for filename in os.listdir(directory):
    filepath = os.path.join(directory, filename)
    if os.path.isfile(filepath):
        os.remove(filepath)
shutil.rmtree(directory)

# display result
display(ds_joint)