// Pooled BQR code, i.e. only the linear quantile model including spatial covariates and local quantile offset, spatially constant scale, no GRF.
functions {
    // Vectorized asymmetric laplace lpdf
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
}
data {
    // Dimensions
    int N; // total number of observations
    int M; // number of grid cells 
    int P; // number of predictors, including spatial covariates

    // data
    matrix[N,P] X; // predictor matrix
    vector[N] y; // observations
    vector[N] yloc; // offset, empirical tau-quantile of observation at grid cell

    // quantile to be recalibrated
    real tau; 
}
parameters {
    // ALD and regression model
    vector[P] beta; // QR coefficients for mu
    real scale; // coefficients for ALD scale
}
model {
    // prior regression coefficients
    real prior_sd = 2.0;
    target += normal_lpdf(beta | rep_vector(0,P), rep_vector(prior_sd,P));

    // prior for ALD scale (log)
    target += normal_lpdf(scale | rep_vector(0,1), rep_vector(1,1));

    // construct parameter vectors for ALD
    vector[N] ALD_locs = X*beta;
    vector[N] ALD_scales = rep_vector(scale,N);

    // vectorized sampling
    target += asym_laplace_lpdf(y-yloc | ALD_locs, exp(ALD_scales), tau);
}