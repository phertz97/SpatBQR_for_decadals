# SpatBQR_for_decadals

Spatial Bayesian Quantile Regression for the calibration of decadal climate prediction of extremes. Code to accompany Ertz and Friederichs (2026, in preparation).

Decadal climate prediction is a key source of near-term information for climate sensitive sectors such as agriculture and forestry. But numerical climate models drift to their own model climate. This drift introduces biases that need to be corrected with statistical post-processing to provide reliable forecasts products. Decision-makers expressed a particular demand for forecasts of climate variability and extreme events. Since the model drift for extremes may differ from the mean drift, flexible post-processing models for the full distribution of a variable, including tail properties, are necessary.

We propose a spatially adaptive Bayesian hierarchical quantile regression model for the calibration of extreme events and non-Gaussian variables. To be able to calibrate extreme quantiles, we pool data in space by modeling the coefficients as 2-dimensional Gaussian random fields. This hierarchical approach enables information sharing across grid cells and makes better use of the information from the prediction system while avoiding overfitting. Compared to independent calibration at each grid cell, the model estimation and spatial consistency are improved. 

This research is conduct within the German Government (BMFTR) funded project ‘Coming Decade’. We train the model on daily maximum temperature hindcasts from the operational decadal prediction system at the German Weather Service (DWD) against ERA5 reanalysis data. The spatial post-processing approach significantly improves the reliability of decadal forecast products, including extremes up to the 99th percentile. This contributes to better decision making for climate-sensitive stakeholders.


## Project structure
```text
SpatBQR_for_deacadals/
├── models/
│   ├── UnivBQR.stan
│   ├── Pooled_BQR.stan
│   └── SpatBQR.stan
├── data/
├── R/
│   ├── NGR-dist_functions.r
│   ├── retry_wrapper.r
│   └── utils.r
├── src/
│   ├── lead_time_polynomials.csv
│   ├── cross_validation.py
│   ├── data_preparation.py
│   ├── file_handling.py
│   ├── SBQR_functions.py
│   ├── SBQR_kriging_functions.py
│   ├── SBQR_utils.py
│   └── UnivBQR_processing.py
├── scripts/
│   ├── Data_preprocessing_hindcasts_tasmax.py
│   ├── NGR-dist_fitting_and_prediction.r
│   ├── Pooled_BQR_fitting.py
│   ├── Pooled_BQR_prediction.py
│   ├── run_UnivBQR.py
│   ├── SBQR_fittgin.py
│   ├── SBQR_kriging.py
│   └── SBQR_prediction.py 
├── results/
├── figures/
├── notebooks/
├── requirements.txt
├── README.md
├── LICENSE
├── spatbqr_env.yml
└── .gitignore
```

## Requirements

The project environment can be created using the provided YAML file. Open a terminal in the project directory and run:

```bash
conda env create -f spatbqr_env.yml
```

Once the installation is complete, activate the environment using:

```bash
conda activate spatbqr_env
```

The environment includes all dependencies and packages specified in the YAML file.

