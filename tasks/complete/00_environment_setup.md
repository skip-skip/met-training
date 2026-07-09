# Phase 0: Environment Setup

## Objective
Set up the conda environment and install all required packages for the project.

## Steps

### 0.1 Create conda environment
```powershell
conda create -n windforecast python=3.14 -y
```

### 0.2 Install packages
```powershell
conda activate windforecast
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn jupyter notebook
```

### 0.3 Verify installation
```powershell
python -c "import pandas; import numpy; import sklearn; import xgboost; import lightgbm; import matplotlib; import seaborn; print('All packages loaded OK')"
```

### 0.4 Register kernel for Jupyter
```powershell
python -m ipykernel install --user --name windforecast --display-name "Python (windforecast)"
```

## Dependencies
- pandas (data manipulation)
- numpy (numerical)
- scikit-learn (linear regression, metrics, train/test split)
- xgboost (gradient boosted trees)
- lightgbm (gradient boosted trees, faster)
- matplotlib + seaborn (visualization)
- jupyter + notebook (development environment)
