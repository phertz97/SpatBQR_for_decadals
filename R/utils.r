########################################################################################################
# Author: Philipp Ertz.
# Last edited: Oct. 14, 2026
#
# Helper functions for NGR-dist.
########################################################################################################

# parse years
get_years_from_nc_time <- function(time_vals, time_units) {
    # split units string
    parts <-strsplit(time_units, " ")[[1]]
    unit <- parts[1]
    ref_time <- as.POSIXct(paste(parts[3:length(parts)], collapse = " "),
                         tz = "UTC")
    # convert to seconds
    multiplier <- switch(unit,
                       "seconds" = 1,
                       "minutes" = 60,
                       "hours"   = 3600,
                       "days"    = 86400,
                       stop("Unsupported time unit: ", unit))
    
    times_parsed <- ref_time + time_vals * multiplier
    years <- as.integer(format(times_parsed, "%Y"))
    return(years)
}

# parse months
get_months_from_nc_time <- function(time_vals, time_units) {
    # split units string
    parts <-strsplit(time_units, " ")[[1]]
    unit <- parts[1]
    ref_time <- as.POSIXct(paste(parts[3:length(parts)], collapse = " "),
                         tz = "UTC")

    # convert to seconds
    multiplier <- switch(unit,
                       "seconds" = 1,
                       "minutes" = 60,
                       "hours"   = 3600,
                       "days"    = 86400,
                       stop("Unsupported time unit: ", unit))

    times_parsed <- ref_time + time_vals * multiplier
    years <- as.integer(format(times_parsed, "%m"))
    return(years)
}

# select nearest grid cell to target lon and lat
nc_sel_nearest <- function(nc, varname, lon_target, lat_target){
    # read lon/lat
    lons <- ncvar_get(nc, "lon")
    lats <- ncvar_get(nc, "lat")
    
    # adapt longitudes if necessary (conversion to -180..180)
    if (any(lons < 0) & lon_target > 180) {
        lon_target <- lon_target - 360
    }
    
    # find closest indices
    i_lon <- which.min(abs(lons - lon_target))
    i_lat <- which.min(abs(lats - lat_target))
    
    # read variable
    ndims <- length(nc$var[[varname]]$dim)
    start <- rep(1, ndims)
    count <- rep(1, ndims)
    
    # parse dimensions
    dimnames <- sapply(nc$var[[varname]]$dim, function(d) d$name)
    
    # read time dimension
    if ("time" %in% dimnames) {
        time_dim <- which(dimnames == "time")
        count[time_dim] <- -1
    }
    
    # set longitude and latitude
    start[which(dimnames == "lon")] <- i_lon
    start[which(dimnames == "lat")] <- i_lat
    
    vals <- ncvar_get(nc, varname, start = start, count = count)
    
    list(value = vals, lon_used = lons[i_lon], lat_used = lats[i_lat], lon_index = i_lon, lat_index = i_lat)
                       
}

# calculate the absolute time from start year and time vectors for July
get_absolute_time <- function(init_years, time_index, month=7) {
    # init_years: numeric vector, e.g. c(2001, 2002, 2003)
    # time_index: numeric vector, e.g. 0:30 (days starting at 0 for July)
    #
    # Returns: a data.frame with init, time, and absolute_time columns

    MONTH_DAYS <- as.integer(
        as.Date(sprintf("%d-%02d-01", init_years[1], month + 1)) -
        as.Date(sprintf("%d-%02d-01", init_years[1], month))
    )

    # Create a matrix for absolute times
    abs_time <- matrix(NA, nrow = length(init_years), ncol = length(time_index))

    for (i in seq_along(init_years)) {
        init <- init_years[i]
        #init <- i
        # Starting reference date: July 1 in the year after initialization
        start_date <- as.Date(sprintf("%d-07-01", init + 1), format="%Y-%m-%d")

        for (j in 1:length(time_index)){
            year_offset <- time_index[j] %/% MONTH_DAYS
            day_in_month <- (time_index[j]-1) %% MONTH_DAYS + 1 # smallest positive residue


            abs_time[i,j] <- as.Date(sprintf("%d-07-%d", init + year_offset+1, day_in_month), format="%Y-%m-%d")
        }

    }

    # Optional: return as data.frame for clarity
    df <- expand.grid(init = init_years, time = time_index)
    df$time_absolute <- as.vector(t(abs_time))

    return(df)
}

normalize_lon <- function(lon) {
  lon[lon < 0] <- lon[lon < 0] + 360
  return(lon)
}