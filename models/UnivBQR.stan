functions {
    real asymmetric_laplace_lpdf(real y, real mu, real sigma, real tau) {
        real z;
        real logC;
        real loss;

        // Numerical safety
        if (sigma <= 0) reject("sigma must be positive");
        if (tau <= 0 || tau >= 1) reject("tau must be in (0,1)");
        
        z = (y - mu) / sigma;
        logC = log(tau) + log1m(tau) - log(sigma);

        if (z < 0) {
            loss = -z * (1 - tau);
        } else {
            loss = z * tau;
        }

        return logC - loss;
    }
}
data {
    // input data
    int<lower=1> N; // time series length
    int<lower=1> K; // number of predictor variables
    matrix[N,K] X; // predictor variables, including 1 column for intercept
    vector[N] y; // observations
    real tau; // quantile to be fitted
}
transformed data {
    // take observational quantile as offset to keep intercept inside the prior range
    real yloc = quantile(y,tau);
}
parameters {
    vector[K] beta; // regression coefficients
    real<lower=0> sigma; // scale of ALD
}
model {
    // priors for beta
    for (b in 1:K){
        target += normal_lpdf(beta[b]|0,10);
    }
    target += gamma_lpdf(sigma|5,2);

    vector[N] mu = X*beta;
    for (i in 1:N){
            target += asymmetric_laplace_lpdf(y[i]-yloc|mu[i],sigma,tau);
    }
}
generated quantities {
    real y_corr = quantile(y,tau); // necessary for properly predicting from the model
}