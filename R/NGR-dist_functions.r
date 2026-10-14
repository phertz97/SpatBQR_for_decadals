# load libraries
library(ncdf4)
library(fields)
library(stringr)
library(foreach)
library(doParallel)
library(crch)
source("R/retry_wrapper.r")
source("R/utils.r")

prepare_CV <- function(data,iter,...){

    # iter is supposed to run from 1:nstart (R-convention)
    if (iter==0){
        return(list(cali=NULL, veri=NULL))
    }
    
    cv_config <- c(...)
    
    if (!"method" %in% names(cv_config)){
        stop("Please specify a CV-method.")
    }
    method <- as.character(cv_config$method)

    # extract necessary data information
    sy_start <- min(data$start_year) # needed for method
    nstart <- length(levels(as.factor(data$start_year)))
    data$start_year <- data$start_year-sy_start # shift start_year to 0

    if (iter> max(data$start_year)-sy_start){
        list(cali=NULL,veri=NULL)
    }

    # split data into training and verification data sets, according to different methods
    if (method=="petal"){
        
        if (!"block_length" %in% names (cv_config)){
            stop("Please specify the parameter block_length for CV-method 'petal'.")
        }
        block_length = as.integer(cv_config$block_length)
        
        # select verification data
        i_ver <- which(data$start_year==iter-1)

        # select training data
        years <- 1:nstart-1
        exclude =  ((iter-1) + 0:(block_length-1)) %% nstart + 1
        i_year = years[-exclude]
        i_cal <- which(data$start_year %in% i_year) # for training
        
    } else if (method=="oos"){
        
        if (!"training_period" %in% names (cv_config)){
            stop("Please specify the parameter training_period for CV-method 'oos'.")
        }
        training_period <- cv_config$training_period
        ytrain_start <- as.integer(strsplit(training_period,":")[[1]][1])
        ytrain_end  <- as.integer(strsplit(training_period,":")[[1]][2])
        ntrain <- length(ytrain_start:ytrain_end) +1

        if (sy_start + iter <= ytrain_end){
            return(list(cali=NULL, veri=NULL))
        }
        
        i_ver <- which(data$start_year==iter-1)
        i_cal <- which(data$year %in% c(ytrain_start:ytrain_end,ytrain_end:(ytrain_end+iter-ntrain)))
        
    } else if (method=="single_split"){
        
        if (iter != 1){
            return(list(cali=NULL, veri=NULL))
        }
        
        if (!"training_period" %in% names (cv_config)){
            stop("Please specify the parameter training_period for CV-method 'single_split'.")
        }
        training_period = cv_config$training_period
        ytrain_start <- as.integer(strsplit(training_period,":")[[1]][1])
        ytrain_end  <- as.integer(strsplit(training_period,":")[[1]][2])
        ytrain <- length(ytrain_start:ytrain_end)
        
        i_ver <- which(!data$year %in% ytrain)
        i_cal <- which(data$year %in% ytrain)
        
    } else if (method=="ferro"){

        if (!"block_length" %in% names (cv_config)){
            stop("Please specify the parameter block_length for CV-method 'petal'.")
        }
        block_length = as.integer(cv_config$block_length)

        if (iter <= block_length){
            return(list(cali=NULL, veri=NULL))
        }

        i_ver <- which(data$start_year==iter-1)
        i_cal <- which(data$year %in% c((iter-block_length-1 + sy_start):(iter-1 + sy_start)))


    } else {stop(paste0("Unknown CV-method: ", method))}

    data_cali <- data[i_cal,]
    data_veri <- data[i_ver,]
    
    return(list(cali=data_cali,veri=data_veri))
}

# calculate anomalies, forecast and observations separately
calc_anomalies <- function(xtrain,xveri,...){

    # calculate mean
    mu_fc <- mean(xtrain$fcst)
    mu_obs <- mean(xtrain$obs)

    # shift data around mean
    xtrain$fcst <- xtrain$fcst - mu_fc
    xtrain$obs <- xtrain$obs - mu_obs
    xveri$fcst <- xveri$fcst - mu_fc
    xveri$obs <- xveri$obs - mu_obs

    # return data
    return(list(data_cali=xtrain,data_veri=xveri))
}

get_anomaly_baseline <- function(iter, data, cv_config, ...){

    ##################
    # split data
    ###################

    data_for_cv_cali <- prepare_CV(data,iter,cv_config)
    data_cali <- data_for_cv_cali$cali

    ######################
    # calculate anomalies
    ######################

    # calculate mean
    mu_obs <- mean(data_cali$obs)

    return(mu_obs)
}

# Model fitting
fit_model <- function(data,...){
    
    # pass arguments
    model_config <- c(...)
    frml.i <- model_config$frml 
    nu.i <- model_config$nu
    mx.i <- model_config$mx
    dist <- model_config$dist
    pol_degr <- model_config$pol_degr
    
    # call to crch()
    crch.t=crch(frml.i,
                dist=dist,
                data=data,
                link.scale="log",
                control=crch.boost(mstop = "cv",
                                         nu=nu.i,
                                         maxit=mx.i,
                                         nfolds=10),
                x=T,
                y=T)

    return(crch.t)
}

predict_model <- function(model, new_data, fanom, ...){

    model_config <- c(...)

    # predict model parameters
    mpr <- predict(model,type=c('location'),newdata=new_data)
    spr <- (predict(model,type=c('scale'),interval='prediction',newdata=new_data))/sqrt(new_data$spread)
    
    # shift and rescale original forecast
    fcst.crch <- c(mpr) + c(spr)*fanom
    
    return(fcst.crch)
}

predict_gauss_quantile <- function(model, new_data, p, ...){

    # predict model parameters
    mpr <- predict(model,type=c('location'),newdata=new_data)
    spr <- (predict(model,type=c('scale'),interval='prediction',newdata=new_data))

    fcst.crch <- qnorm(p,mpr,spr)

    return(fcst.crch)
}

run_model <- function(iter, data_train, data_pred, forecast, fit_config, cv_config, model_config,...){
    
    ##################
    # split data
    ###################

    data_for_cv_cali <- prepare_CV(data_train,iter,cv_config)
    data_cali <- data_for_cv_cali$cali
    data_for_cv_veri <- prepare_CV(data_pred,iter,cv_config)
    data_veri <- data_for_cv_veri$veri

    ######################
    # calculate anomalies
    ######################

    if (fit_config$anom_flag==TRUE){
        df = calc_anomalies(data_cali, data_veri)
        data_cali <- df$data_cali
        data_veri <- df$data_veri
    }

    ##############
    # train model
    ##############

    model_config$cv_idx <- iter
    fit <- retry_wrapper(fit_model, data_cali, model_config)

    # save file
    if (fit_config$save_fits==TRUE){
        filename <- sprintf("%s_%s_fit_%s_cell_%s.RData", model_config$mod_name, fit_config$cv_method, model_config$cv_idx, model_config$icell)
        fit.dir <- file.path(fit_config$output_dir, "model_fits")
        if (!dir.exists(fit.dir)) {
            dir.create(fit.dir, recursive = TRUE)
        }
        save(fit,file=file.path(fit.dir, filename))
    }

    ################
    # predict model
    ################

    fanom <- forecast[,iter,] - rowMeans(forecast[,iter,],na.rm=T) 
    preds_model <- predict_model(model=fit, new_data = data_veri, fanom=fanom, model_config)
    obs_veri <- unlist(data_veri$obs)
    
    return(list(fc_cal = preds_model, obs_veri = obs_veri))
}

run_model_gauss <- function(iter, data_train, data_pred, fit_config, cv_config, model_config,...){

    ##################
    # split data
    ###################

    data_for_cv_cali <- prepare_CV(data_train,iter,cv_config)
    data_cali <- data_for_cv_cali$cali
    data_for_cv_veri <- prepare_CV(data_pred,iter,cv_config)
    data_veri <- data_for_cv_veri$veri

    ######################
    # calculate anomalies
    ######################

    if (fit_config$anom_flag==TRUE){
        df = calc_anomalies(data_cali,data_veri)
        data_cali <- df$data_cali
        data_veri <- df$data_veri
    }

    ##############
    # train model
    ##############

    model_config$cv_idx <- iter
    fit <- retry_wrapper(fit_model, data_cali, model_config)

    # save file
    if (fit_config$save_fits==TRUE){
        filename <- sprintf("%s_%s_fit_%s_cell_%s.RData", model_config$mod_name, fit_config$cv_method, model_config$cv_idx, model_config$icell)
        fit.dir <- file.path(fit_config$output_dir, "model_fits")
        if (!dir.exists(fit.dir)) {
            dir.create(fit.dir, recursive = TRUE)
        }
        save(fit,file=file.path(fit.dir, filename))
    }

    ################
    # predict model
    ################

    preds_model <- array(NA, c(ntime.fc, length(q.levels)))
    for (p in 1:length(q.levels)){
        preds_model[,p] <- predict_gauss_quantile(model=fit, new_data = data_veri, p=q.levels[p])
    }

    obs_veri <- unlist(data_veri$obs)

    return(list(fc_cal = preds_model, obs_veri = obs_veri))
}

