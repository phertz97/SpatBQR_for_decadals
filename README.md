# SpatBQR_for_decadals

Spatial Bayesian Quantile Regression for the calibration of decadal climate prediction of extremes. Code to accompany Ertz and Friederichs (2026, in preparation).

Initialized decadal climate prediction is a key source of near-term information for climate sensitive sectors such as agriculture and forestry. But the used numerical models will eventually drift to their own model climate state. This drift introduces biases that need to be corrected with statistical post-processing to provide reliable forecasts products. In co-production efforts, decision-makers expressed a particular demand for forecasts of climate variability and extreme events. Since the effects of the model drift in the tail of the distribution may differ from the effects on the mean, it is necessary to tailor flexible post-processing models to the full distribution of a variable, including tail properties. 

We propose a spatially adaptive Bayesianhierarchical quantile regression model to target the calibration of extreme events and non-Gaussian variables. To address the increased training data demand for the prediction of extreme quantiles, we use spatial pooling by modeling the coefficients as 2-dimensional Gaussian random fields. This hierarchical approach enables information sharing across grid cells, thereby making better use of the information from the prediction system. Compared to independent calibration at each grid cell, the model estimation and spatial consistency are improved. 

Our research is conduct within the German Government (BMFTR) funded project ‘Coming Decade’. We train the model on daily maximum temperature hindcasts from the operational decadal prediction system at the DWD based on MPI-ESM-1.2-LR against ERA5 observations. Combining the decadal prediction system with the spatial postprocessing approach improves the reliability of decadal forecast products, including extremes up to the 99th percentile. This contributes to better decision making by climate-sensitive stakeholders.

## Project structure
```text
SpatBQR_for_deacadals/
├── models/
│   ├── UnivBQR.stan
│   ├── Pooled_BQR.stan
│   └── SpatBQR.stan
├── data/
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
└── .gitignore
```

## Requirements


## Literature

