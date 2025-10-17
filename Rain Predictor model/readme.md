# Intro

! Hello Everyone my name is vaibhav verma . This is my Machine learning model to predict the rain in specific area 
I used a weatherAUS datasheet to train this model. 
i used 80% of data to train this model and 20% to predict the result

# INSTALL IMPORTANT MODULE
import pandas 
from sklearn.utils import resample
import matplotlib.pyplot
import seaborn
# ......
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
# ......
import numpy 
import matplotlib.pyplot
import seaborn
# .......
from sklearn.preprocessing import StandardScaler

# ....
import time

# ......
from sklearn.linear_model import LogisticRegression

# ....
from sklearn.tree import DecisionTreeClassifier

# Neural Network
from sklearn.neural_network import MLPClassifier

# Random Forest
from sklearn.ensemble import RandomForestClassifier

# Light GBM
import lightgbm as lgb

import catboost
import xgboost

from mlxtend.classifier import EnsembleVoteClassifier
from mlxtend.plotting import plot_decision_regions
