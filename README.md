# Appliances Energy Prediction

A machine learning project that predicts appliance energy consumption
Appliances, measured in watt-hours, Wh) on the UCI Appliances Energy Prediction dataset using Ridge Regression and Random Forest Regressor, evaluated on an `80/20` chronological train/test split.

## Dataset Overview
- Dataset: UCI Appliances Energy Prediction (`data/energydata_complete.csv`)
- Dimensions: `19,735` rows and `29` initial columns
- Target (`Appliances` in Wh):
  - Mean: `97.69 Wh` | Std Dev: `102.52 Wh`
  - Median (50%): `60.00 Wh` (IQR: `50.00 Wh` to `100.00 Wh`)
  - Range: `10.00 Wh` (min) to `1,080.00 Wh` (max)
- Train / Test Split: Chronological `80/20` split (`15,788` training samples and `3,947` testing samples) to preserve time order and avoid future leakage.

## Link to DataSet
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction 
