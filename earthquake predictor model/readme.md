# Intro
! Hello Everyone My name is vaibhav verma. This is my machine Learning Model Using keras and sklearn also matplotlib for mapping 
Their is a datasheet of recent earthquake data and this model analyse the datasheet and predict the result 
I am using 80% to datasheet to train the model and 20% to predict the model

#  important module
import numpy 
import pandas 
import matplotlib.pyplot as plt
import datetime
import time
from mpl_toolkits.basemap import Basemap
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler