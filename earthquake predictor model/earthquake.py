import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import time
from mpl_toolkits.basemap import Basemap
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler

from sklearn.model_selection import GridSearchCV
from scikeras.wrappers import KerasRegressor 

data = pd.read_csv("database.csv")
print(data.columns)
data = data[['Date', 'Time', 'Latitude', 'Longitude', 'Depth', 'Magnitude']]
data.head()

data['Timestamp_Obj'] = pd.to_datetime(
    data['Date'] + ' ' + data['Time'], 
    format='%m/%d/%Y %H:%M:%S', 
    errors='coerce'
)


data['Timestamp'] = (data['Timestamp_Obj'].astype(np.int64) // 10**9)


final_data = data.drop(['Date', 'Time', 'Timestamp_Obj'], axis=1).dropna(subset=['Timestamp'])

final_data.head()



m = Basemap(projection='mill',llcrnrlat=-80,urcrnrlat=80, llcrnrlon=-180,urcrnrlon=180,lat_ts=20,resolution='c')

longitudes = data["Longitude"].tolist()
latitudes = data["Latitude"].tolist()

x,y = m(longitudes,latitudes)

fig = plt.figure(figsize=(12,10))
plt.title("All affected areas")
m.plot(x, y, "o", markersize = 2, color = 'blue')
m.drawcoastlines()
m.fillcontinents(color='coral',lake_color='aqua')
m.drawmapboundary()
m.drawcountries()
plt.show()

X = final_data[['Timestamp', 'Latitude', 'Longitude']].values.astype('float32') 
y = final_data[['Magnitude', 'Depth']].values.astype('float32') 



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, X_test.shape) 


scaler = MinMaxScaler()

# Fit the scaler ONLY on the training data (X_train)
X_train_scaled = scaler.fit_transform(X_train)


X_test_scaled = scaler.transform(X_test)


if X_train_scaled.ndim != 2:
    X_train_scaled = X_train_scaled.reshape(-1, X_train_scaled.shape[-1])


if y_train.ndim != 2:
    
    y_train = y_train.reshape(-1, 2)

if X_test_scaled.ndim != 2:
    X_test_scaled = X_test_scaled.reshape(-1, X_test_scaled.shape[-1])
if y_test.ndim != 2:
    y_test = y_test.reshape(-1, 2)





print("Shape of y_train right before fit:", y_train.shape)
print("Shape of y_test right before fit:", y_test.shape)




def create_model(neurons, activation, optimizer, loss):
    model = Sequential()
    model.add(Dense(neurons, activation=activation, input_shape=(3,)))
    model.add(Dense(neurons, activation=activation))
    model.add(Dense(2, activation='linear'))
    
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
    
    return model
model = KerasRegressor (build_fn=create_model, verbose=0)


neurons = [16]

batch_size = [10]
epochs = [10                                                                                                               equential()
model.add(Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)))
model.add(Dense(16, activation='relu'))
model.add(Dense(y_train.shape[1], activation='linear')) # CORRECT REGRESSION OUTPUT

# Compile using proper regression metrics
model.compile(
    optimizer='SGD', 
    loss='mse', # Mean Squared Error (Loss)
    metrics=['mae'] # Mean Absolute Error (A good, interpretable metric)
)

model.fit(
    X_train_scaled, 
    y_train, # <--- y_train must be the NumPy array defined above
    batch_size=10, 
    epochs=20, 
    verbose=1, 
    validation_data=(X_test_scaled, y_test) # <--- X_test_scaled and y_test (NumPy array)
)

[test_loss, test_mae] = model.evaluate(X_test_scaled, y_test,  verbose=0)
print("Evaluation result on Test Data : Loss (MSE) = {}, MAE = {}".format(test_loss, test_mae))

