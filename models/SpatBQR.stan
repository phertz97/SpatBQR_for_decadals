// SpatBQR-code. Scale model is spatially constant. GRFs refer to beta.2, i.e. linear lead time, when no init predictor is provided.
functions {
    // Vectorized asymmetrische laplace lpdf
    real asym_laplace_lpdf(vector y, vector mu, vector sigma, real tau) {
        int N = num_elements(y);
        real lp = 0;
        vector[N] r = y - mu;  // Residuals
        vector[N] z;
        
        // transform residuals
        for (n in 1:N) {
          if (r[n] >= 0)
            z[n] = tau * r[n] / sigma[n];
          else
            z[n] = -(1 - tau) * r[n] / sigma[n];
        }
        
        // Sum over vectorized Log-Likelihood
        lp = -sum(z) - sum(log(sigma)) + N * log(tau * (1 - tau));
        return lp;
    }
    // great circle distance, input in degrees
    real haversine_distance(vector x1, vector x2, real R) {
        // Umrechnung Grad -> Radiant
        real lat1 = x1[2] * pi() / 180.0;
        real lon1 = x1[1] * pi() / 180.0;
        real lat2 = x2[2] * pi() / 180.0;
        real lon2 = x2[1] * pi() / 180.0;
        
        real dlat = lat2 - lat1;
        real dlon = lon2 - lon1;
        
        real a = square(sin(dlat / 2)) + cos(lat1) * cos(lat2) * square(sin(dlon / 2));
        a = fmin(1, fmax(0, a)); // clamp to [0,1]
        real c = 2 * atan2(sqrt(a), sqrt(1 - a));
        
        return R * c; // Distance on sphere
    }
    // exponential covariance function
    real exp_cov(real h, real sigma, real rho) {
        if (h == 0)
            return square(sigma);  // Variance
        
        return square(sigma) * exp(-h / rho);
    }
}
data {
    // Dimensions
    int N; // total number of observations
    int M; // number of grid cells 
    int P; // number of predictors, including spatial covariates

    // data
    array[M,2] real coords; // grid cell coordinates, lon-lat in degrees
    matrix[N,P] X; // predictor matrix
    vector[N] y; // observations
    array[N] int<lower=1, upper=M> gridcell; // grid cell indicator vector
    vector[N] yloc; // offset, empirical tau-quantile of observation at grid cell

    // quantile to be recalibrated
    real tau; 
}
transformed data {
    // set constants
    real R = 6371.0; // Earth Radius in km

    // calculate distance matrix from coords
    matrix[M, M] D; //distance matrix
    
    for (i in 1:M) {
        for (j in i:M) {
            real dist = haversine_distance(to_vector(coords[i,]), to_vector(coords[j,]), R);
            D[i, j] = dist;
            D[j, i] = dist;  // symmetric
        }
        D[i, i] = 0; // 0s on diagonal
    }
}
parameters {
    // ALD and regression model
    vector[P] beta; // QR coefficients for mu
    real scale; // coefficients for ALD scale

    // Covariance structure of (currently 2) GRFs
    vector<lower=1e-6>[1] sigma; // process standard deviations
    vector<lower=1e-6>[1] rho; // ranges/length scales
    vector<lower=0>[1] tau2; // nuggets

    // GRF representations
    vector[M] a2_field; // GRF representations (0 mean) for local scale correction
}
model {
    // prior regression coefficients
    real prior_sd = 2.0;
    target += normal_lpdf(beta | rep_vector(0,P), rep_vector(prior_sd,P));

    // prior for ALD scale (log)
    target += normal_lpdf(scale | rep_vector(0,1), rep_vector(1,1));

    // priors for process parameters
    target += gamma_lpdf(sigma | rep_vector(5,1), rep_vector(5,1));
    target += gamma_lpdf(rho | rep_vector(200,1), rep_vector(1,1));
    target += normal_lpdf(tau2 | rep_vector(0,1), rep_vector(1,1)); // half normal

    // calculate covariance matrices
    matrix[M, M] K_a2;

    for (i in 1:M) {
        for (j in i:M) {

            real c_a2= exp_cov(D[i, j], sigma[1], rho[1]);
            K_a2[i, j] = c_a2;
            K_a2[j, i] = c_a2;  // symmetric
    }
        K_a2[i, i] = K_a2[i, i] + square(tau2[1]); // noise term on diagonal
    }

    // sample from 0-mean GRFs for covariance structure
    target += multi_normal_lpdf(a2_field | rep_vector(0, M), K_a2);

    // construct parameter vectors for ALD
    vector[N] ALD_locs = X*beta;
    vector[N] ALD_scales = rep_vector(scale,N);

    // apply GRF corrections
    for (j in 1:N){
        ALD_locs[j] = ALD_locs[j] + a2_field[gridcell[j]] * X[j,2];
    }

    // vectorized sampling
    target += asym_laplace_lpdf(y-yloc | ALD_locs, exp(ALD_scales), tau);
}