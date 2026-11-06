'''
Fits the final Spatial Bayesian Quantile Regression Model for cross-validation 
iterations. Spatial subset, quantile and further model specifications are
selected under 'Experiment run configurations'.

Author: Philipp Ertz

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

# ---------------
# Load libraries
# ---------------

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
from src.SBQR_utils import smooth_field
from src.file_handling import read_data, crop_ds
from src.data_preparation import prepare_gridcell_data, get_grid_information, prepare_model_df
from src.SBQR_functions import prepare_pred_matrix
from src.cross_validation import prepare_cv, get_valid_cv_iterations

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
incl_mean = True # whether to use the ensemble mean predictor
exp_name = "ferro" # run name that appears in the file name

# Stan configurations
stan_file = "models/SpatBQR.stan"
nfield = 1 # number of GRFs, corresponding to code file
num_chains = 1 # choose freely
num_samples = 100 # original value 250
num_warmup = 200 # oringal value: 200
save_warmup = True

# where to store the fit results
out_dir = Path(f"results/")
fit_dir = out_dir/f"{model_name}/q{q_level*100:.0f}/model_fits/"
os.makedirs(fit_dir, exist_ok=True)
if fit_monthly==True:
    file_tag = "_monthly"
else:
    file_tag = ""

# filenames for predictions and observations
prediction_file = "./data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc" # only europe
observation_file = "./data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc" # is global

# filename(s) for further covariate(s)
LSF_file = "./data/sftlf_fx_MPI-ESM1-2-LR_esm-hist_r1i1p1f1_gn.nc" # is global

# model parameters
ncell_train = 110 # number of random selected grid cells for training
ly_pol_degree = 3
ncoef_per_pred = 4
model_config = {
    "ly_pol_degree": ly_pol_degree,
    "ncoef_per_pred": 4,
    "incl_mean": incl_mean
}

# experiment configurations
train_period = "1961:1990"
cv_bl = 10

# prepare cross-validation
cv_config = {
    "training_period":train_period,
    "method":cv_method,
    "block_length": cv_bl
}

# -----------------------------------------------------------------------------
# Read data
# -----------------------------------------------------------------------------

# read prediction/observation files
ds_pred, ds_obs = read_data(prediction_file, observation_file)
grid_config = get_grid_information(ds_pred)

# read spatial covariate data (Land-fraction)
ds_lsf = xr.open_dataset(LSF_file)
ds_lsf = crop_ds(ds_lsf, ds_pred)

# smooth land sea fraction (9 grid cell neighborhood mean)
LSF_field = ds_lsf.copy().sftlf.values
LSF_smooth = np.zeros_like(LSF_field)
nlon = grid_config["nlon"]
nlat = grid_config["nlat"]
for ilon in range(nlon):
    for ilat in range(nlat):
        LSF_smooth[ilat,ilon] = smooth_field(LSF_field,ilat,ilon)

spatial_preds = {
    #"lon":lon_grid,
    "lat":grid_config["lat_grid"], 
    "LF":LSF_smooth.T/100
}

df = prepare_model_df(
    ds_pred,
    ds_obs,
    spatial_preds,
    q_level,
    fit_monthly
)

# -----------------------------------------------------------------------------
# Select spatial subset
# -----------------------------------------------------------------------------

# prepare spatial cross-validation folds
ncell = grid_config["ncell"]
np.random.seed(1960)
nfold = int(ncell/ncell_train)
CV_train = np.random.choice(ncell,ncell, replace=False)
CV_train = CV_train.reshape(ncell_train, nfold)

# select training and verification grid cells
icell_train = CV_train[:,subset]
icell_train.sort()

# select sdata for subset
df_train = df[df.group.isin(icell_train)].reset_index(drop=True)

# shift group column by 1 (for alignment with Stan)
cell_map = pd.Series(np.arange(ncell_train)+1, index=np.unique(df_train.group))
df_train.loc[:,"group"] = df_train["group"].map(cell_map)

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
# Perform cross-validation over hindcast start years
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
    lon_train = grid_config["lon_grid"].flatten()[icell_train]
    lat_train = grid_config["lat_grid"].flatten()[icell_train]
    coords = np.column_stack((lon_train,lat_train))
    
    # prepare predictor matrix X
    X = prepare_pred_matrix(X_train, **model_config)
    ncoef = X.shape[1]
    print(f"Number of coefficients: {ncoef}")
    print(f"Running cv-round {time_cv_idx} for experiment {exp_name}...")
    
    # -------------------------------------------------------------------------
    # Define sampler initialization for Stan
    # -------------------------------------------------------------------------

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

    # data for stan model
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
    file_name = fit_dir/f"{model_name}_{exp_name}_fit_q{q_level*100:.0f}_tasmax_subset_{subset+1}_sy_{time_cv_idx}{file_tag}.csv"
    print(file_name)
    fit_df.to_csv(file_name, index=False)
