'''
Fits the final Spatial Bayesian Quantile Regression Model for cross-validation 
iterations. Spatial subset, quantile and further model specifications are
selected under 'Experiment run configurations'.

Settings:
- subset: spatial fold to use
- cv_method
- fit_monthly:
- incl_mean
- exp_name

Further possible changes if desired:
- stan_file
- nfield
- out_dir

Sampler configurations:
- num_chains
- num_samples
- num_warmup
- save_warmup

CV_configurations
- cv_bl: block length for methods 'ferro' and 'bayes'
'''

# standard libraries
import os
from tqdm import tqdm
from pathlib import Path

# third party imports
import numpy as np
import pandas as pd
import xarray as xr

# Stan
import stan
import nest_asyncio
nest_asyncio.apply()
os.environ["STAN_NUM_THREADS"] = "4" # What does this do?

# specific functions
from src.file_handling import read_data, crop_ds, prepare_gridcell_data
from src.SBQR_utils import smooth_field
from src.SBQR_functions import prepare_pred_matrix, set_priors
from src.cross_validation import prepare_cv, get_valid_cv_iterations

#------------------------------------------------------------------------------
# Experiment run configurations
#------------------------------------------------------------------------------

model_name = "SpatBQR"
variable = "tasmax"
q_level = 0.75
subset = 0 # select from 0-5
cv_method = "ferro" # chose from 'ferro', 'oos', 'bayes'
start_idx = 3
end_idx = 42
fit_monthly = True # whether to pool all days of one month
incl_mean = True # whether to use the ensemble mean predictor
exp_name = "test_LSF" # run name that appears in the file name

# Stan configurations
stan_file = "models/SpatBQR.stan"
nfield = 1 # number of GRFs, corresponding to code file
num_chains = 1 # choose freely
num_samples = 100 # original value 250
num_warmup = 200 # oringal value: 200
save_warmup = True

# where to store the fit results
out_dir = Path(f"results/")
fit_dir = out_dir/f"SpatBQR/q{q_level*100:.0f}/model_fits/"
os.makedirs(fit_dir, exist_ok=True)

# Specify filenames for predictions and observations
prediction_file = out_dir/"data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc" # only europe
observation_file = out_dir/"data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc" # is global

# Specify filename(s) for further covariate(s)
LSF_file = out_dir/"data/sftlf_fx_MPI-ESM1-2-LR_esm-hist_r1i1p1f1_gn.nc" # is global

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
nc_scale = 1 # number of predictors for scale (1=constant)

# Experiment configurations
train_period = "1961:1990" # only required for cv-method 'oos'
cv_bl = 10
nday_per_month = 31 
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""

cv_config = {
    "training_period":train_period,
    "method":cv_method,
    "block_length": cv_bl
}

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

# -----------------------------------------------------------------------------
# Prepare training and verification data
# ----------------------------------------------------------------------------- 

# Preparation for gridcell vector for stan
i_group = icell_train.tolist()
spatial_preds = {
    "lat":lat_grid, 
    "LF":LSF_smooth.T/100
}

# Collect predictor data for training locations
dfs_train = []
for ic in tqdm(icell_train):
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
    
    dfs_train.append(data_gc)
    
df_train = pd.concat(dfs_train).reset_index(drop=True)
ndata = df_train.shape[0]

# -----------------------------------------------------------------------------
# Perform cross-validation in time
# -----------------------------------------------------------------------------

for time_cv_idx in cv_start_years[start_idx:end_idx]:

    # -------------------------------------------------------------------------
    # Select and preprocess data for CV-fold
    # -------------------------------------------------------------------------
    
    X_train, X_veri = prepare_cv(
        df_train,
        iter=time_cv_idx,
        method=cv_method, 
        training_period=train_period,
        block_length=cv_bl
    )
    
    # calculate anomalies
    loc_means_pred = X_train.groupby(X_train["group"]).ens_mean.mean()
    loc_means_obs = X_train.groupby(X_train["group"]).y.mean()

    group_mean_train = X_train["group"].map(loc_means_pred)
    group_mean_veri = X_veri["group"].map(loc_means_pred)
    
    X_train["ens_mean"] = X_train["ens_mean"] - group_mean_train
    X_train["raw_quantile"] = X_train["raw_quantile"] - group_mean_train
    X_train["y"] = X_train["y"] - X_train["group"].map(loc_means_obs)

    X_veri["ens_mean"] = X_veri["ens_mean"] - group_mean_veri
    X_veri["raw_quantile"] = X_veri["raw_quantile"] - group_mean_veri
    X_veri["y"] = X_veri["y"] - X_veri["group"].map(loc_means_obs)
    
    # calculate local quantile offset
    yloc = X_train.groupby(X_train["group"]).y.quantile(q_level)
    grid_cell = X_train["group"].values
    yloc_vec = X_train["group"].map(yloc).values 
    
    # calculate coordinate matrix np.array[M,2]
    lon_train = lon_grid.flatten()[icell_train]
    lat_train = lat_grid.flatten()[icell_train]
    coords = np.column_stack((lon_train,lat_train))
    
    # prepare predictor matrix X
    X = prepare_pred_matrix(X_train, **model_config)
    ncoef = X.shape[1]
    print(f"Number of coefficients: {ncoef}")
    
    # -------------------------------------------------------------------------
    # Define priors and initialization for Stan
    # -------------------------------------------------------------------------
    
    print(f"Running cv-round {time_cv_idx} for experiment {exp_name}...")

    print("Get priors")
    prior_dict = set_priors(ncoef, nfield, ncell_train)

    # Initialization for sampler
    init0 = {
        "beta": [0]*ncoef,
        "sigma": [1]*nfield,
        "rho": [200]*nfield,
        "tau2": [0.5]*nfield,
        "a2_field":[0]*ncell_train,
        "scale": 0
    }

    init = []
    for i in range(num_chains):
        init.append(init0)
        
    # -------------------------------------------------------------------------
    # Fit model
    # -------------------------------------------------------------------------

    # Data for stan model
    SBQR_data = {
        "N":X_train.shape[0], 
        "M":ncell_train,
        "P":ncoef,
        "coords":coords.tolist(),
        "X":X.tolist(),
        "y":X_train.y.values.tolist(),
        "gridcell":grid_cell.tolist(),
        "yloc":yloc_vec.tolist(),
        "tau":q_level,
    }

    print(f"Using stan code from {stan_file}")
    with open(stan_file) as f:
        stan_code = f.read()
    SBQR = stan.build(stan_code,SBQR_data)
    
    fit = SBQR.sample(
        num_chains=num_chains,
        num_samples=num_samples, 
        num_warmup=num_warmup, 
        save_warmup=save_warmup,
        init=init
    )

    # -------------------------------------------------------------------------
    #  Store results
    # -------------------------------------------------------------------------

    fit_df = fit.to_frame()
    file_name = fit_dir/f"{model_name}_{exp_name}_fit_{q_level:.2f}_tasmax_subset_{subset+1}_sy_{time_cv_idx}{file_tag}.csv"
    print(file_name)
    fit_df.to_csv(file_name, index=False)
