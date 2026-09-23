"""
This module contains functions for the data preparation, model training, prediction
and verification of the Spatial Bayesian Quantile Regression (SBQR).
"""

__author__ = "Philipp Ertz"
__version__ = "2.1.0"
__all__ = [
    "prepare_pred_matrix",
    "predict_model",
    "set_priors",
    "predict_start_year",
    "predict_model_component",
]

import numpy as np
import pandas as pd
from src.cross_validation import prepare_cv

def prepare_pred_matrix(data: pd.DataFrame, **kwargs) -> np.array:
    '''
    Subroutine to turn the training data frame into the predictor matrix that can be fitted by SBQR.
    '''    
    
    # pass kwargs 
    pol_degr = kwargs.get("ly_pol_degree")
    incl_mean = kwargs.get("incl_mean")

    # read lead time polynomials
    pols = pd.read_csv("src/lead_time_polynomials.csv").values[:,:pol_degr]
    ly_idx = (data["lead_year"].values - 1).astype("int32")
    pols_long = pols[ly_idx,:]
    
    # intercept
    Xmat_i = np.column_stack((np.repeat(1,data.shape[0]),))
    for pol in range(pol_degr):
        Xmat_i = np.column_stack((
            Xmat_i,
            pols_long[:,pol]                     
        ))
    
    # ensemble mean part
    if incl_mean==True:
        mean_mat = Xmat_i*np.tile(data["ens_mean"].values,(Xmat_i.shape[1],1)).T
    
        # combine matrices
        Xmat = np.column_stack((Xmat_i, mean_mat))
    else:
        Xmat = Xmat_i
    
    # standardize lon & lat
    if "lon" in data.columns:
        lon_vec = (data["lon"].values - np.unique(data["lon"].values).mean())/np.unique(data["lon"].values.std())
        Xmat = np.column_stack((Xmat,lon_vec))

    if "lat" in data.columns:
        lat_vec = (data["lat"].values - np.unique(data["lat"].values).mean())/np.unique(data["lat"].values.std())
        Xmat = np.column_stack((Xmat,lat_vec))

    if "LF" in data.columns:
        Xmat = np.column_stack((Xmat, data["LF"].values))

    # add spatial predictors
    #Xmat = np.column_stack((Xmat_i, mean_mat, lon_vec, lat_vec, data["LF"].values))
    
    return(Xmat)

def predict_model(
        fit:pd.DataFrame, 
        newdata:np.array, 
        loc_idx:np.array,
        q_offset:np.array=None,
        version:str="v1",
        **kwargs
    ) -> pd.DataFrame:
    '''
    Predicts one decadal data set of new quantiles from SBQR V2, using the fitted parameter samples
    and a new predictor matrix. The local offset can be provided as yloc. 
    SBQR V2 has an additional GRF as correction for the ensemble predictor in column 8 (py)).
    The prediction is performed via the posterior mean of the location parameter.

    Parameters
    ----------
    fit : pd.DataFrame
        A fit object containing the posterior draws of the paramters. It is
        possible to supply the output of krig_parameter().

    newdata : np.array[Nveri,P]
        A predictor matrix, containing a new set of covariate values for the prediction.

    loc_idx : np.array[Nveri]
        A vector containing the index following C++ convention [1-Nveri] 
        to which grid cell each row of newdata belongs.
    
    q_offset : np.array[Nstat], optional
        A vector containing the local quantile offset values.

    nmax: integer, optional
        Maximum number of draws used for prediction.

    Returns
    -------
    q_preds : pd.DataFrame of dimension [Nveri,2]
        Column 1 contains the group and column 2 the new prediction value.
    '''
    
    Ndraw = fit.shape[0]
    Ncoef = len(fit.filter(like="beta.").columns)
    N = newdata.shape[0]
    Nloc = len(np.unique(loc_idx))

    nmax = Ndraw
    if version == "GRF_only":
        pass
    else:
        if newdata.shape[1]!=Ncoef:
            #pass
            raise ValueError(f"Dimension mismatch. There are {Ncoef} estimated coefficients but newdata contains {newdata.shape[1]} columns.")

    if version=="nonspatial":
        field_size = Nloc
    else:
        field_size = len(fit.filter(like="a2_field").columns)
        if field_size != Nloc:
            raise ValueError(f"Dimension mismatch: Found {Nloc} grid cells in data, but {field_size} grid cells in fit.")

    # broadcast q_offset
    loc_idx = pd.Series(loc_idx)
    if q_offset is not None:
        qoff_long = loc_idx.map(q_offset).values
    else:
        qoff_long = np.repeat(0,len(loc_idx))
        
    # array for storing predictions
    posterior_samples = np.zeros((nmax,newdata.shape[0]))

    # loop over posterior draws
    for k in range(nmax):

        # predict quantile model
        posterior_samples[k,:] = qoff_long
        if version in ["v2.1", "nonspatial"]:
            mu_k = fit.filter(like="beta.").loc[k,:].values 
            posterior_samples[k,:] += (mu_k * newdata).sum(axis=1)

        # predict GRF additions
        if version=="v2":
            a2_field_k = fit.filter(like="a2_field").loc[k,:].values
            group = pd.Index(range(1,len(a2_field_k)+1))
            a2_field_k = pd.Series(a2_field_k, index=group)
            a2_field_long = loc_idx.map(a2_field_k)

            posterior_samples[k,:] += a2_field_long * newdata[:,8]

        if version=="v2.1" or version=="GRF_only":
            a2_field_k = fit.filter(like="a2_field").loc[k,:].values
            group = pd.Index(range(1,len(a2_field_k)+1))
            a2_field_k = pd.Series(a2_field_k, index=group)
            a2_field_long = loc_idx.map(a2_field_k)

            posterior_samples[k,:] += a2_field_long * newdata[:,1]
    
    predictions = posterior_samples.mean(axis=0)

    out_df = pd.DataFrame({"group":loc_idx, "RQ": predictions}).reset_index(drop=True)

    return(out_df)

def set_priors(ncoef, nfield, ncell):
     
    # coefficients
    beta_prior = np.tile((0,2),(ncoef,1))
    beta_s_prior = np.tile((0,2),(1,1))

    # Covariance parameters
    sigma_prior = np.tile((5,5),(nfield,1))
    rho_prior = np.tile((200,1),(nfield,1))
    tau2_prior = np.tile((0,1),(nfield,1))

    # GRF representations: mean
    a1_field_mean = np.repeat(0,ncell)
    a2_field_mean = np.repeat(0,ncell)

    # GRF representations, std.
    a1_field_std = np.repeat(2,ncell)
    a2_field_std = np.repeat(2,ncell)
        
    # priors for GRF representation in double sampling (if update-stan-file is used)
    GRF_std_min = [sigma_prior[ifield,0].copy()/sigma_prior[ifield,1].copy() for ifield in range(nfield)] 
    a1_field_std = np.repeat(GRF_std_min[0], ncell)
    a2_field_std = np.repeat(GRF_std_min[-1], ncell)

    prior_dict = {
        # priors
        "beta_prior":beta_prior.tolist(),
        "sigma_prior": sigma_prior.tolist(),
        "rho_prior": rho_prior.tolist(),
        "tau2_prior": tau2_prior.tolist(),
        "a2_field_mean": a2_field_mean.copy().tolist(),
        "a2_field_std": a2_field_std.copy().tolist(),
        "scale_prior": beta_s_prior.flatten(),
    }

    return prior_dict

def predict_start_year(
        fit : pd.DataFrame,
        data_train : pd.DataFrame,
        data_pred : pd.DataFrame,
        iter : int,
        cv_method : str,
        train_period : str,
        q_level : float,
        model_config : dict,
        version : str="v1",
        block_length : int=10,
        **kwargs
) -> pd.DataFrame:
    '''
    Wrapper function for the prediction of SBQR_v2. Depending on input data and fit, 
    it predicts one temporal CV-fold of either the training locations,
    or the prediction locations. The function manages the cross-validation
    and the anomaly calculation.
    '''
    nmax = kwargs.get("nmax")
    if nmax is None:
        nmax = fit.shape[0]
    
    # perform CV
    X_train, _ = prepare_cv(
        data_train,
        iter=iter, 
        method=cv_method, 
        training_period=train_period,
        block_length = block_length
    )

    _, X_veri = prepare_cv(
        data_pred,
        iter=iter, 
        method=cv_method, 
        training_period=train_period,
        block_length=block_length
    )

    # get individually standardized init-vector ["t"]
    training_years = np.unique(X_train.start_year.values)
    verification_years = np.unique(X_veri.start_year.values)
    years_norm = np.unique(np.concatenate((training_years,verification_years)))
    yt_min = years_norm.min()
    yt_max = years_norm.max()
    yt_mapping = -0.5 + (years_norm - yt_min)/(yt_max-yt_min)
    yt_mapping = pd.Series(yt_mapping, index=years_norm)
    X_train["t"] = X_train["start_year"].map(yt_mapping)
    X_veri["t"] = X_veri["start_year"].map(yt_mapping)

    # calculate anomalies
    loc_means_pred = X_train.groupby(X_train["group"]).ens_mean.mean()
    loc_means_obs = X_train.groupby(X_train["group"]).y.mean()
    X_train["ens_mean"] = X_train["ens_mean"] - X_train["group"].map(loc_means_pred)
    X_train["raw_quantile"] = X_train["raw_quantile"] - X_train["group"].map(loc_means_pred)
    X_train["y"] = X_train["y"] - X_train["group"].map(loc_means_obs)
    X_veri["ens_mean"] = X_veri["ens_mean"] - X_veri["group"].map(loc_means_pred)
    X_veri["raw_quantile"] = X_veri["raw_quantile"] - X_veri["group"].map(loc_means_pred)
    X_veri["y"] = X_veri["y"] - X_veri["group"].map(loc_means_obs)    
    
    # calculate local quantile offset and groups for Stan input
    yloc = X_train.groupby(X_train["group"])["y"].quantile(q_level)
    X_pred = prepare_pred_matrix(X_veri, **model_config)

    # perform prediction
    qpred = predict_model(fit, X_pred, loc_idx=X_veri.group, q_offset=yloc, version=version, nmax=nmax)
    return(qpred)

def predict_model_component(        
        fit:pd.DataFrame, 
        newdata:np.array, 
        loc_idx:np.array,
        q_offset:np.array=None,
        component:str="offset",
        **kwargs
    ) -> pd.DataFrame:
    '''
    Predicts one decadal data set of new quantiles from SBQR V2, using the fitted parameter samples
    and a new predictor matrix. The local offset can be provided as yloc. The model parts for prediction
    are selected via input.

    Parameters
    ----------
    fit : pd.DataFrame
        A fit object containing the posterior draws of the paramters. It is
        possible to supply the output of krig_parameter().

    newdata : np.array[Nveri,P]
        A predictor matrix, containing a new set of covariate values for the prediction.

    loc_idx : np.array[Nveri]
        A vector containing the index following C++ convention [1-Nveri] 
        to which grid cell each row of newdata belongs.
    
    q_offset : np.array[Nstat], optional
        A vector containing the local quantile offset values.

    component : str
        A string specifying the model part that is predicted. Select from
        offset, unconditional, conditional, spatial, GRF_a1 or GRF_a2.

    Returns
    -------
    q_preds : pd.DataFrame of dimension [Nveri,2]
        Column 1 contains the group and column 2 the new prediction value.
    '''
    
    Ndraw = fit.shape[0]
    Ncoef = len(fit.filter(like="beta.").columns)
    N = newdata.shape[0]
    Nloc = len(np.unique(loc_idx))

    nmax = kwargs.get("nmax")
    if nmax is None:
        nmax = Ndraw

    if newdata.shape[1]!=Ncoef:
        #pass
        raise ValueError(f"Dimension mismatch. There are {Ncoef} estimated coefficients but newdata contains {newdata.shape[1]} columns.")

    field_size = len(fit.filter(like="a2_field").columns)
    if field_size != Nloc:
        raise ValueError(f"Dimension mismatch: Found {Nloc} grid cells in data, but {field_size} grid cells in fit.")

    # broadcast q_offset
    loc_idx = pd.Series(loc_idx)
    if q_offset is not None:
        qoff_long = loc_idx.map(q_offset).values
    else:
        qoff_long = np.repeat(0,len(loc_idx))
        
    # array for storing predictions
    posterior_samples = np.zeros((nmax,newdata.shape[0]))

    # loop over posterior draws
    for k in range(nmax):
        
        # broadcast a2_field
        a2_field_k = fit.filter(like="a2_field").loc[k,:].values
        group = pd.Index(range(1,len(a2_field_k)+1))
        a2_field_k = pd.Series(a2_field_k, index=group)
        a2_field_long = loc_idx.map(a2_field_k)
        
        # predict
        mu_k = fit.filter(like="beta.").loc[k,:].values
        n_ucond = int(np.floor(len(mu_k)-2)/2)
        
        posterior_samples[k,:] = qoff_long
        if component=="offset":
            pass
            
        elif component=="unconditional":
            posterior_samples[k,:] += (mu_k[:n_ucond]*newdata[:,:n_ucond]).sum(axis=1)
            
        elif component=="conditional":
            posterior_samples[k,:] += (mu_k[n_ucond:(2*n_ucond)]*newdata[:,n_ucond:(2*n_ucond)]).sum(axis=1)
            
        elif component=="spatial":
            posterior_samples[k,:] += (mu_k[2*n_ucond:]*newdata[:,2*n_ucond:]).sum(axis=1)
            
        elif component=="GRF":
            posterior_samples[k,:] += a2_field_long * newdata[:,1]

        elif component=="qmodel":
            posterior_samples[k,:]  += (mu_k[:]*newdata[:,:]).sum(axis=1)

        elif component=="statistical":
            posterior_samples[k,:] += (mu_k[:n_ucond]*newdata[:,:n_ucond]).sum(axis=1) # unconditional
            posterior_samples[k,:] += (mu_k[n_ucond:(2*n_ucond)]*newdata[:,n_ucond:(2*n_ucond)]).sum(axis=1) # spatial
            posterior_samples[k,:] += a2_field_long * newdata[:,1] # GRFs
            
        else:
            raise ValueError("Model component not available.")
    
    predictions = posterior_samples.mean(axis=0)

    out_df = pd.DataFrame({"group":loc_idx, "RQ": predictions}).reset_index(drop=True)

    return(out_df)