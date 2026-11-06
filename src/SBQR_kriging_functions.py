"""
SBQR_kriging_functions.

Author: Philipp Ertz, pertz@uni-bonn.de
Created: 2026-05-13
Project: Coming Decade, Ex2Use

Functions for the spatial interpolation of the GRFs in SpatBQR.
"""

import numpy as np
import xarray as xr
import pandas as pd
import scipy as scp
from tqdm import tqdm

def haversine_distance(coord1: np.array, coords: np.array, R: float=6371.0) -> np.array:
    """
    Calculates the great-circle distance (Haversine distance) between 
    one coordinate and a vector of coordinates on a sphere 
    with radius R (in km).

    Parameters
    ----------
    coord1 : array-like of shape (2,)
        [longitude, latitude] in degrees.
    coords : array-like of shape (N, 2)
        Comparison coordinates [longitude, latitude] in degrees.
    R : float, optional
        Radius of the sphere, default = 6371 km (Earth radius).

    Returns
    -------
    distances : np.ndarray of shape (N,)
        great-circle distances in the same units as R.
    """
    # convert input to np.array
    coord1 = np.asarray(coord1)
    coords = np.asarray(coords)

    # convert degrees to rad
    lon1, lat1 = np.deg2rad(coord1)
    lon2, lat2 = np.deg2rad(coords[:, 0]), np.deg2rad(coords[:, 1])

    # deltas
    dlon = lon2 - lon1
    dlat = lat2 - lat1

    # Haversine-formula
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))

    return R * c


def exp_cov(d: np.array, sigma: float, rho: float) -> np.ndarray:
    '''
    Calculates the exponential covariance Kernel for distances d, process variance sigma and range rho.

    Parameters
    ----------
    d : np.array of any shape
        distances
    sigma : float
        process variance
    rho : float
        decay/range parameter, correlation length in the same unit as d

    Returns
    -------
    cov : np.array of shape d.shape
        covariances
    
    '''
    
    cov = sigma**2 * np.exp( - d / rho )
    
    return(cov)

def draw_cond_GRF(
        theta: np.array, 
        /,
        xgiven: np.array, 
        xnew: np.array, 
        alpha: float=0, 
        sigma: float=1, 
        rho: float=100, 
        *,
        dist_given: np.array=None,
        dist_new: np.array=None,
        dist_cross: np.array=None,
        sample: bool=False
    ):
    '''
    Draws one conditional representation of a Gaussian Random Field (GRF)     
    with mean alpha, sill sigma and range rho at the coordinates xnew, 
    given the observations theta at coordinates xgiven.

    Parameters
    ----------
    theta : np.array of shape (N)
        observed representations of the GRF
    xgiven: np.array of shape (N, 2)
        observation coordinates [Lon,Lat] in degrees
    xnew : np.array of shape (J,2)
        prediciton coordinates [Lon,Lat] in degrees
    alpha : float
        process mean, default alpha=0
    sigma : float
        process variance, default sigma=1
    rho : flaot
        process range (in km), default rho=100 km
    dist_given : np.array od shape (N,N)
        distance matrix in km for given locations
        may be provided to speed up computation
    dist_new : np.array of shape (J,J)
        distance matrix in km for new locations
        may be provided to speed up computation
    dist_cross : np.array of shape(N,J)
        cross distance matrix in km
        may be provided to speed up computation
    sample : logical
        if True, the interpolation is done by sampling from the conditional
        distribution, if False, the function returns the kriging estimate, 
        i.e. the conditional expectation.
        
    Returns
    -------
    theta_new : np.array of shape (Nnew,)
        conditional representations of the GRF at the new locations
    
    '''
    
    # input shapes
    N = xgiven.shape[0]
    J = xnew.shape[0]

    # calculate covariance matrix of training locations
    if dist_given is None:
        dist_given = np.zeros((N,N))
        for i in range(N):
            dist_given[:,i] = haversine_distance(xgiven[i],xgiven)
    else:
        if dist_given.shape != (N,N):
            raise ValueError("Shape of procided dist_given does not \
            match coordinates.")
    K_given = exp_cov(dist_given, sigma, rho)
    K_inv = np.linalg.solve(K_given, np.diag(np.tile(1,N)))

    # calculate covariance matrix of interpolated locations
    if dist_new is None:
        dist_new = np.zeros((J,J))
        for i in range(J):
            dist_new[:,i] = haversine_distance(xnew[i],xnew)
    else:
        if dist_new.shape != (J,J):
            raise ValueError("Shape of providec dist_new does not \
            match coordinates.")
    K_new = exp_cov(dist_new, sigma, rho)

    # calculate cross covariance
    if dist_cross is None:
        dist_cross = np.zeros((N,J))
        for i in range(J):
            dist_cross[:,i] = haversine_distance(xnew[i],xgiven)
    else:
        if dist_cross.shape != (N,J):
            raise ValueError("Shape of provided dist_cross does not \
            match coordinates.")
            
    K_cross = exp_cov(dist_cross, sigma, rho)

    # kriging estimate
    alpha_vec = np.repeat(alpha,max(N,J))
    theta_new_mean = alpha_vec[:J] + K_cross.T @ K_inv @ (theta - alpha_vec[:N])

    if sample==True:
        # conditional covariance matrix
        theta_cov = K_new - K_cross.T@K_inv@K_cross
    
        # sample new representations
        theta_new = scp.stats.multivariate_normal.rvs(theta_new_mean, theta_cov)
        return(theta_new)
    else: 
        return(theta_new_mean)

def draw_cond_GRF_it(
        theta: np.array, 
        /,
        xgiven: np.array, 
        xnew: np.array, 
        alpha: float=0, 
        sigma: float=1, 
        rho: float=100, 
        *,
        dist_given: np.array=None,
        dist_new: np.array=None,
        dist_cross: np.array=None,
        sample: bool=False,
        batch_size: int=100,
    ):
    '''
    Draws iteratively conditional representations of one Gaussian Random Field (GRF)     
    with mean alpha, sill sigma and range rho at the coordinates xnew, 
    given the observations theta at coordinates xgiven. The process goes as described 
    in Ertz & Friederichs (2025), but instead of lon-lat boxes, it uses random subsets.

    Parameters
    ----------
    theta : np.array of shape (N)
        observed representations of the GRF
    xgiven: np.array of shape (N, 2)
        observation coordinates [Lon,Lat] in degrees
    xnew : np.array of shape (J,2)
        prediciton coordinates [Lon,Lat] in degrees
    alpha : float
        process mean, default alpha=0
    sigma : float
        process variance, default sigma=1
    rho : flaot
        process range (in km), default rho=100 km
    dist_given : np.array od shape (N,N)
        distance matrix in km for given locations
        may be provided to speed up computation
    dist_new : np.array of shape (J,J)
        distance matrix in km for new locations
        may be provided to speed up computation
    dist_cross : np.array of shape(N,J)
        cross distance matrix in km
        may be provided to speed up computation
    sample : logical
        if True, the interpolation is done by sampling from the conditional
        distribution, if False, the function returns the kriging estimate, 
        i.e. the conditional expectation.
        
    Returns
    -------
    theta_new : np.array of shape (Nnew,)
        conditional representations of the GRF at the new locations
    
    '''
        
    # input shapes
    N = xgiven.shape[0]
    J = xnew.shape[0]

    # get batches
    nbatch = np.ceil(J/batch_size).astype("int")

    # assign batches randomly
    np.random.seed(J) # keep function deterministic
    cell_idx_resample = np.random.choice(J,J,replace=False)

    # remove random seed for sampling
    np.random.seed(None)

    batch_idx = np.zeros(nbatch).tolist()
    for i in range(nbatch):
        if i < nbatch:
            batch_idx[i] = cell_idx_resample[(i*batch_size):((i+1)*batch_size)]
        else:
            batch_idx[i] = cell_idx_resample[(i*batch_size):]

    theta_new = np.full(J,np.nan)
    
    # loop over batches
    for ibatch in range(nbatch):

        # select batch observations, given coords, new coords
        if ibatch == 0:
            # condition on observations theta
            xgiven_batch = xgiven
            theta_batch = theta
        else:
            # condition on observations theta and last draw
            xgiven_batch = np.concatenate(
                (
                    xgiven,
                    xnew[batch_idx[ibatch-1],:]
                ),
                axis=0
            )
            theta_batch = np.concatenate(
                (
                    theta,
                    theta_new[batch_idx[ibatch-1]]
                ),
                axis=0
            )
            
        xnew_batch = xnew[batch_idx[ibatch],:]

        N_batch = xgiven_batch.shape[0]
        J_batch = xnew_batch.shape[0]
        
        # calculate batch distance matrices
        dist_given = np.zeros((N_batch,N_batch))
        for i in range(N_batch):
            dist_given[:,i] = haversine_distance(xgiven_batch[i],xgiven_batch)

        dist_new = np.zeros((J_batch,J_batch))
        for i in range(J_batch):
            dist_new[:,i] = haversine_distance(xnew_batch[i],xnew_batch)
        
        dist_cross = np.zeros((N_batch,J_batch))
        for i in range(J_batch):
            dist_cross[:,i] = haversine_distance(xnew_batch[i],xgiven_batch)
        
        # call draw_cond_GRF for batch
        theta_new[batch_idx[ibatch]] = draw_cond_GRF(
            theta_batch,
            xgiven = xgiven_batch,
            xnew = xnew_batch,
            alpha = alpha,
            sigma = sigma,
            rho = rho,
            dist_given = dist_given,
            dist_new = dist_new,
            dist_cross = dist_cross,
            sample = sample
        )

    return(theta_new)

def krig_parameter(
        fit:pd.DataFrame,
        par_name:list,
        coords:np.array,
        coords_new: np.array,
        idx_train: list,
        sample = False
    ) -> pd.DataFrame:
    '''
    Interpolates the posterior draws (fit) for the SBQR parameters (par_name)
    to the prediction locations (coords_new) given the fit locations (coords)
    and returns a fit-like pd.DataFrame. Wrapper function for draw_cond_GRF().
    The funtion returns the full field, including training locations.
    
    Parameters
    ----------
    fit : pd.DataFrame (as output from stan.sample.to_frame())
        Stan fit 
    par_name : list of str
        names of interpolated parameters in order of appearance in stan code
    coords : array of shape (Ntrain,2)
        fit coordinates [Lon, Lat] in degrees
    coords_new : array of shape (Nveri,2)
        interpolation coordinates [Lon, Lat] in degrees
    idx_train : list of int
        list of the positions of the training grid cells inside the flattened coordinate field
    sample : logical
        whether to sample from a conditional Multivariate normal (True) or to only calculate 
        the kriging estimate (False)

    Returns
    -------
    out_df : pd.DataFrame 
        fit-like data frame, but the fit parameters are replaced by the interpolated parameters
    '''
    # check input
    Npar = len(par_name)
    Ndraw = fit.shape[0]
    Ntrain = coords.shape[0]
    Nveri = coords_new.shape[0]
    Nfull = Ntrain + Nveri
    idx_interpolate = np.setdiff1d(np.arange(Nfull), idx_train)
    
    for i in par_name:
        if fit.filter(like=par_name[0]).shape[1]!=Ntrain:
            raise ValueError("Shape of training coordinates does not match fit.")

    # create output data-frame
    out_df = fit.copy()
    
    # calculate distance matrices
    dist_given = np.zeros((Ntrain,Ntrain))
    for i in range(Ntrain):
        dist_given[:,i] = haversine_distance(coords[i],coords)

    dist_new = np.zeros((Nveri,Nveri))
    for i in range(Nveri):
        dist_new[:,i] = haversine_distance(coords_new[i],coords_new)

    dist_cross = np.zeros((Ntrain,Nveri))
    for j in range(Nveri):
        dist_cross[:,j] = haversine_distance(coords_new[j],coords)

    # perform parameter interpolation
    for p in tqdm(range(Npar)):
        
        # drop fit representations
        cols_train = [f"{par_name[p]}.{i+1}" for i in range(Ntrain)]
        cols_new = [f"{par_name[p]}.{i+1}" for i in range(Nveri)]
        insert_pos = out_df.columns.get_loc(cols_train[0])
        out_df = out_df.drop(columns=cols_train)

        # construct full field data frame
        cols_full = [f"{par_name[p]}.{i+1}" for i in range(Nveri+Ntrain)]

        # split data frame at insertion point
        left = out_df.iloc[:, :insert_pos]
        right = out_df.iloc[:, insert_pos:]
        
        # get parameters and fit representations
        par_fit = fit.filter(like=par_name[p])
        theta_old = par_fit.values
        theta_new = np.zeros((Ndraw,Nveri))
        
        for idraw in range(Ndraw):
            theta = par_fit.iloc[idraw,:].values
            alpha = 0
            sigma = fit.filter(like="sigma").values[idraw,p]
            rho = fit.filter(like="rho").values[idraw,p]

            if Nveri>=150:
                # use iterative sampling
                theta_new[idraw,:] = draw_cond_GRF_it(
                    theta,
                    xgiven=coords,
                    xnew=coords_new,
                    alpha=alpha,
                    sigma=sigma,
                    rho=rho,
                    dist_given=dist_given,
                    dist_new=dist_new,
                    dist_cross=dist_cross,
                    sample=sample
                )
            else:
                # use standard sampling
                theta_new[idraw,:] = draw_cond_GRF(
                    theta,
                    xgiven=coords,
                    xnew=coords_new,
                    alpha=alpha,
                    sigma=sigma,
                    rho=rho,
                    dist_given=dist_given,
                    dist_new=dist_new,
                    dist_cross=dist_cross,
                    sample=sample
                )

        # collect theta_old and theta_new
        col_order = []
        for i in range(Nfull):
            if i in set(idx_train):
                col_order.append(theta_old[:,list(idx_train).index(i)])
            else:
                col_order.append(theta_new[:,list(idx_interpolate).index(i)])

        theta_full_df = pd.DataFrame(np.column_stack(col_order), columns=cols_full, index=fit.index)
        
        # concat output data frame
        out_df = pd.concat([left, theta_full_df, right], axis=1)
    
    return(out_df)