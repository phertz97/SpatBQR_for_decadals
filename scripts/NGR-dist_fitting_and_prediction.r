########################################################################################################
# Author: Philipp Ertz.
# Last edited: Jul. 23, 2026
#
# Operational processing script for NGR-dist on full training data, using cv-method "ferro".
# The predictions and observations are read only grid cell wise.
# 
# Call script:Rscript NGR-dist_grid_cell_wise_full_ts_batch.r cmin cmax run.new (int, int, bool)
########################################################################################################

source("R/NGR-dist_testing_functions.r")
source("R/utils.r")
library("abind")

##############################
# data-related configurations
##############################

args <- commandArgs(trailingOnly=TRUE)
cmin <- args[1]
cmax <- args[2]
run.new <- args[3]

variable <- "tasmax" # "tasmax"
decadals <- "1960:2010" # maximum: 1960:2010
period_train <- "1961:1990" # period is only used for training
period_ref <- "1961:1990" # reference period for climatology
q.levels <- c(0.5,0.75,0.99)

# anomalies
anom_flag <- TRUE

###############################
# model-related configurations
###############################

mod_name <- "NGR-dist"

# polynomial degree of drift and trend polynomial (predictors as in standard DeFoReSt)
pol_degr <- 3
trend_degr <- 0

#########################################
# Cross-validation related configuration
#########################################

cv_method <- "ferro" # "oos" or "petal" or "ferro"
cv_bl <- 10 # blocklength
ncores <- 6 # number of cores for parallel processing #ncores = 1 -> sequential processing, only first CV-iteration per grid cell, fits storesd
save_fits <- ncores==1
fit_monthly <- TRUE
if (fit_monthly==TRUE){
    file_tag <- "_monthly"
    print("Fitting mode is set to monthly.")
    fit_function <- run_model_gauss
} else {
    file_tag <- ""
    print("Fitting mode is set to daily.")
    fit_function <- run_model
}
nday_per_month <- 31

######################################
# CRCH configurations
######################################

nu.i <- 0.05
mx.i <- 500
dist <- "gaussian"
frml.i <- as.formula(paste('obs~fcst*poly(lead,degree=pol_degr)|spread*poly(lead,degree=pol_degr)', sep="")) # !!!Trend removed!!!

#######################
# parse configurations
#######################

obs_file <- "data/tasmax_day_reanalysis_era5_19600101-20201231_july_regridded_t63.nc"
pred_file <- "data/tasmax_day_MPI-ESM1-2-LR_dcppA-hindcast_sy_1961-2010_ly_1-10_july_europe.nc"

# parse model parameter configuration # pretty sure, I won't need this
ncoef_per_pred <- (pol_degr+1)*(trend_degr + 1)
n_pred <- 4 # intercept and mean for mu, intercept and spread for scale
ncoef <- ncoef_per_pred * n_pred

#####################################
# Read data and align them spatially
#####################################

# Observation data
obs_nc <- nc_open(obs_file)

# Prediction data
fc_nc <- nc_open(pred_file)

# check dimensions of prediction data
dim_names <- sapply(fc_nc$var[[variable]]$dim, function(d){d$name})
target_order <- c("ensemble","start_year","time","lat","lon")
perm <- match(target_order, dim_names)
ndims = length(dim_names)

# Coordinate axes
lon_obs <- ncvar_get(obs_nc, "lon") %% 360
lat_obs <- ncvar_get(obs_nc, "lat")
lon_fc  <- ncvar_get(fc_nc, "lon") %% 360
lat_fc  <- ncvar_get(fc_nc, "lat")

# get tolerance
lat_diff <- abs(diff(lat_obs))
eps_lat  <- if (length(lat_diff)) median(lat_diff) / 2 else 1e-6

# Check longitude (Wrap around 0°)
d_lon <- diff(range(lon_fc))
if (d_lon > 180) {  # Section crosses 0°
  lon_sel <- lon_obs >= min(lon_fc[lon_fc > 180]) | lon_obs <= max(lon_fc[lon_fc <= 180])
} else {
  lon_sel <- lon_obs >= min(lon_fc) & lon_obs <= max(lon_fc)
}
lat_sel <- lat_obs >= min(lat_fc)-eps_lat & lat_obs <= max(lat_fc)+eps_lat

# Crop
obs_crop <- ncvar_get(obs_nc, variable)[lon_sel, lat_sel, ]

# Check dimensions
if (length(lon_fc) != sum(lon_sel)){
    stop("Longitude vectors of prediction and observation files do not match. Please verify input.")
}
if (length(lat_fc) != sum(lat_sel)){
    stop("Latitude vectors of prediction and observation files do not match. Please verify input.")
}

# Parse grid information
nlon <- length(lon_fc)
nlat <- length(lat_fc)
ncell <- nlon*nlat

# Lon lat index grid (for indexing)
idx_grid <- expand.grid(lat = 1:nlat, lon = 1:nlon) # I want lat to increase first
lon_i_grid <- idx_grid["lon"] # latitude increases first
lat_i_grid <- idx_grid["lat"]

##############################################
# Align prediction & observation data in time
##############################################

time <- ncvar_get(obs_nc, "time")
time.unit <- obs_nc$dim$time$units
obs.year <- get_years_from_nc_time(time, time.unit)
start.years <- ncvar_get(fc_nc, "start_year")
nstart <- length(start.years)
nlead <- length(levels(factor(ncvar_get(fc_nc,"lead_year"))))

# cut off observations before first predicted year
if (min(obs.year) <= start.years[1]){
    obs.year.min <- start.years[1] + 1
} else {
    obs.year.min <- min(obs.year)
}

# cut off observations after last predicted year
if (max(obs.year) >= start.years[1]+nlead){
    obs.year.max <- start.years[nstart] + nlead
} else {
    obs.year.max <- max(obs.year)
}

# cut off decadals predating first observation
if (start.years[1] < obs.year.min - 1){
    start.year.min <- obs.year.min -1
} else {
    start.year.min <- start.years[1]
}

# cut off decadals with unavailable observations at the end
if (start.years[nstart] + nlead > obs.year.max){
    start.year.max <- obs.year.max - nlead
} else {
    start.year.max <- start.years[nstart]
}

# obtain start year vector and lead year array
start.year.v <- as.integer(start.year.min:start.year.max)
sy.idx <- which(start.years==start.year.min):which(start.years==start.year.max)
lead.year <- ncvar_get(fc_nc, "lead_year")[,sy.idx,1] +1

##################################################
# Select month from files with monthly resolution
##################################################

# obtain the rest of the dimensions, independent of grid
nens <- fc_nc$dim$ensemble$len
fc_len <- fc_nc$dim$time$len # length of individual forecast length
ndata_cell <- fc_len*nstart

# get observation time indices for available years
obs.time.idx <- which(obs.year >= as.integer(obs.year.min) & obs.year <= as.integer(obs.year.max))
obs.year <- obs.year[obs.time.idx]

#############################################
# Collect final configurations
#############################################

# collect configurations in lists
cv_config <- list()
model_config <- list()

# construct configuration for cross-validation
cv_config$method <- cv_method
cv_config$block_length <- cv_bl
cv_config$training_period <- period_train

# construct configurations to pass to fit_model()
model_config$mod_name <- mod_name # model name
model_config$pol_degr <- pol_degr # maximal polynomial degree of tau-dependeny
model_config$mx <- mx.i # maximum number of iterations
model_config$nu <- nu.i # learning rate
model_config$frml <- frml.i # formula
model_config$dist <- dist # distribution model

# configurations for fit round
fit_config <- list() # basic lookup dictionary for stuff
fit_config$anom_flag <- anom_flag
fit_config$output_dir <- paste0("results/NGR-dist")
fit_config$cv_method <- cv_method
fit_config$save_fits <- save_fits

print(paste0(mod_name, ", ncoef=", ncoef))

##############################
# find valid CV-iterations
##############################

data_cv <- data.frame(
    start_year=rep(start.year.v,each=fc_len),
    year=rep(start.year.v, each=fc_len) + c(lead.year)
)

valid_folds <- c()
for (i in 1:nstart){
    if (!is.null(prepare_CV(data_cv,i,cv_config)$cali)){
        valid_folds <- c(valid_folds,i)
    }
}

nfolds <- length(valid_folds)

############################################
# create ooutput netCDF for the predictions
############################################

fname <- sprintf("NGR-dist_%s_predictions%s.nc", cv_method, file_tag)
pred.dir <- file.path(fit_config$output_dir,"predictions")
out.file <- file.path(pred.dir,fname)
if (!dir.exists(file.path(fit_config$output_dir, "predictions"))) {
    dir.create(file.path(fit_config$output_dir, "predictions"), recursive = TRUE)
}

if (run.new==TRUE){

    # create array to store recalibrated values
    nens <- nens * nday_per_month
    quantile_dim <- ncdim_def("quantile", "", vals = q.levels, longname = "quantile")

    # ----- Define dimensions -----
    #member_dim <- ncdim_def("member", "", vals = 1:nens, longname = "ensemble member")
    init_dim   <- ncdim_def("init", "year", vals = as.integer(start.year.v[valid_folds]))
    time_dim   <- ncdim_def("time", "days", vals = (1:fc_len))
    lat_dim    <- ncdim_def("lat", "degrees_north", vals = lat_fc)

    lon.var.vals <- ifelse(lon_fc>180,lon_fc-360,lon_fc)
    lon_dim    <- ncdim_def("lon", "degrees_east", vals = lon.var.vals)

    # ----- Define main variable -----
    tasmax_def <- ncvar_def(
        name = "tasmax",
        units = "K",
        dim = list(quantile_dim, init_dim, time_dim, lat_dim, lon_dim),
        longname = "daily maximum surface air temperature",
        prec = "float"
    )

    # ----- Define additional coordinate variables -----
    time_abs_def <- ncvar_def(
    name = "time_absolute",
    units = "days since 1970-01-01",
    dim = list(init_dim, time_dim),
    missval = NA,
    longname = "absolute time",
    prec = "double"
    )

    lead_year_def <- ncvar_def(
    name = "lead_year",
    units = "year",
    dim = list(init_dim, time_dim),
    missval = NA,
    longname = "lead year",
    prec = "double"
    )

    # ----- Create the file -----
    nc <- nc_create(file=out.file, vars = list(tasmax_def, time_abs_def, lead_year_def))
    preds.calibrated <- array(NA, c(nens, nfolds, fc_len, nlat, nlon))

} else {

    # ----- Load existing file -----
    nc <- nc_open(file=out.file, write=TRUE)
    preds.calibrated <- ncvar_get(nc, "tasmax")

    # ----- get dimensions -----
    member_dim <- nc$dim$member
    init_dim   <- nc$dim$init
    time_dim   <- nc$dim$time
    lat_dim    <- nc$dim$lat
    lon_dim    <- nc$dim$lon
}

nc_close( nc )

##########################
# Loop over all grid cells
##########################

# cell and time series selection inside grid-cell loop
for (icell in cmin:cmax){

    ilon <-  idx_grid$lon[icell]
    ilat <- idx_grid$lat[icell]

    # select observation data for grid cell
    ds_obs <- nc_sel_nearest(obs_nc, variable, lon_fc[ilon], lat_fc[ilat])$value
    ds_obs <- ds_obs[obs.time.idx] # do not forget to crop here

    # select prediction data for grid cell. File comes as [NTIME,NLON,NLAT,NENS,NSTART]
    ds_fc <- aperm(
                ncvar_get(
                    fc_nc,
                    variable,
                    start=c(ilon,ilat,1,1,1),
                    count=c(1,1,-1,-1,-1)
                    ),
                c(3,2,1)
                )

    # only take valid start years
    ds_fc <- ds_fc[,sy.idx,]

    # calculate ensemble mean and spread
    fcst <- list()

    if (fit_monthly==TRUE){
        ens_mean <- ens_spread <-  vector(mode="numeric", length=nstart*fc_len)
        ens_fc <- array(NA, c(dim(ds_fc)[1]*nday_per_month, dim(ds_fc)[2:3]))
        for (is in 1:nstart){
            for (il in 1:nlead){
                iloc <- (is-1)*fc_len + ((il-1)*nday_per_month +1):(il*nday_per_month)
                ens_mean[iloc] <- mean(c(ds_fc[,is,((il-1)*nday_per_month +1):(il*nday_per_month)]))
                ens_spread[iloc] <- var(c(ds_fc[,is,((il-1)*nday_per_month +1):(il*nday_per_month)]))
                ens_fc[,is,iloc-(is-1)*fc_len] <- matrix(rep(ds_fc[,is,((il-1)*nday_per_month +1):(il*nday_per_month)], nday_per_month), c(nens*nday_per_month,fc_len))
            }
        }

        fcst$mean <- ens_mean
        fcst$spread <- ens_spread
        fcst$raw <- aperm(ens_fc,c(3,2,1)) # NGR-boost function requires shape [NTIME,NSTART,NENS]

    } else {
        fcst$mean <- apply(ds_fc, MARGIN=c(2,3), FUN=mean, na.rm=T)
        fcst$spread <- apply(ds_fc, MARGIN= c(2,3), FUN=var, na.rm=T)
        fcst$raw <- aperm(ds_fc,c(3,2,1)) # NGR-boost function requires shape [NTIME,NSTART,NENS]
    }


    ###########################
    # construct data frame xdf
    ###########################

    # construct observation matrix
    obs.mat <- array(NA, c(fc_len,nstart))
    for (i in 1:nstart){
        obs.mat[,i] <- ds_obs[obs.year %in% (i+as.integer(start.year.min)):(as.integer(start.year.min)+i+nlead-1)]
    }

    data <- data.frame(fcst = c(fcst$mean),
                       spread = c(fcst$spread),
                       obs = c(obs.mat),
                       lead=c(lead.year),
                       start_year = rep(start.year.v,each=fc_len),
                       init = (rep(start.year.v,each=fc_len) - mean(start.year.v))/(start.year.max-start.year.min), # normalized startyear
                       year = rep(start.year.v,each=fc_len) + c(lead.year),
                       res = c(fcst$mean)-c(obs.mat)
    )

    model_config$icell <- icell

    #########################################
    # run cross-validation folds in parallel
    #########################################

    # initilialize parallel processing
    if (ncores > 1){

        print(paste0("Grid cell: ", icell , " Start multicore processing..."))
        # initialize cluster
        cl <- makeCluster(ncores)
        registerDoParallel(cl)
        clusterExport(cl, varlist=list( "model_config", "fit_config", "cv_config", "pol_degr"))

        # run CV folds in parallel
        res.list <- foreach(ifold = valid_folds,
                          .combine = function(x, y) {
                                          list(
                                            fc_cal = abind(x$fc_cal, y$fc_cal, along=3),
                                            obs_veri = cbind(x$obs_veri, y$obs_veri)
                                          )
                          },
                          .packages=c("crch") ) %dopar% {

            tryCatch({
                # eigentliche Arbeit
                    fit_function(iter = ifold,
                      data_train = data,
                      data_pred = data,
                      forecast=fcst$raw,
                      fit_config = fit_config,
                      model_config = model_config,
                    cv_config = cv_config
            )

            }, error = function(e) {
                cat("Fehler in Iteration", i, "\n")
                cat("Fehlermeldung:", conditionMessage(e), "\n")
                traceback <- capture.output(sys.calls())
                cat(paste(traceback, collapse = "\n"))
                stop(e)
            })

        }

        stopCluster(cl)

        # join output files to matrices
        preds_cal <- aperm(res.list$fc_cal, c(2,3,1))

    } else {

        # run CV folds sequentially
        print(paste0("Grid cell: ", icell , " Start sequential processing..."))
        if (fit_monthly==TRUE){
            fc.dim.out <- length(q.levels)
        } else {
            fc.dim.out <- nens
        }
        preds_cal <- array(NA, c(fc_len, length(valid_folds), fc.dim.out))# run CV folds sequentially
        obs_veri <- array(NA, c(fc_len, length(valid_folds)))

        for (ifold in valid_folds){
                    res <- fit_function(iter = ifold,
                      data_train = data,
                      data_pred = data,
                      forecast=fcst$raw,
                      fit_config = fit_config,
                      model_config = model_config,
                      cv_config = cv_config
            )
            preds_cal[,ifold-min(valid_folds)+1,] <- res$fc_cal
            obs_veri[,ifold-min(valid_folds)+1] <- res$obs_veri
        }

        preds_cal <- aperm(preds_cal,c(3,2,1))
    }

    #########################
    # collect grid cell data
    #########################

    nc <- nc_open(out.file, write=TRUE)
    ncvar_put(nc, "tasmax", start=c(1,1,1,ilat,ilon), count=c(-1,-1,-1,1,1), preds_cal)
    nc_close( nc )
}


# ----- Write data -----

time_abs <- get_absolute_time(start.year.v[valid_folds], time_dim$vals,mon)$time_absolute
time_abs_matrix <- matrix(as.Date(time_abs, origin="1970-01-01"),c(nfolds,fc_len), byrow=T)

nc <- nc_open(out.file, write=TRUE)
ncvar_put(nc, "time_absolute", time_abs_matrix)

# Global attributes
ncatt_put(nc, 0, "title", "Example NetCDF with ensemble dimension")
ncatt_put(nc, 0, "history", paste("Created on", Sys.time()))

# Close file
nc_close( nc )
