# Data preprocessing

## Contents
1. Sources for Data (ERA5, MPI-ESM-1.2-LR) including links
2. Preprocessing ERA5
3. Preprocessing MPI-ESM-1.2-LR hindcasts

## Files
- grid-file for MPI-ESM-1.2-LR

## Preprocessing of ERA5
**Month selection and temporal concatenation:**

```cdo -mergetime -selmonth <infiles> <outfile>```

**Regridding to MPI-ESM-1.2-LR grid:**
 
```cdo -remapcon,grid_MPI_ESM.txt tasmax_day_reanalysis_era5_19600101-20201231_july.nc tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc```

## Preprocessing of MPI-ESM-1.2-LR
see script `scripts/Data_preparation_hindcasts_tasmax_daily.py`