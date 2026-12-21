import tensorflow as tf
import keras
from keras import layers
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


TEAMS = [
    ["Mercedes"],
    ["Ferrari"],
    ["Red Bull Racing"],
    ["Williams"],
    ["Force India"],
    ["Renault"],
    ["Toro Rosso"],
    ["Sauber"],
    ["McLaren"],
    ["Haas F1 Team"],
    ["Manor Racing"],
    ["Racing Point"],
    ["AlphaTauri"],
    ["Alpine"],
    ["Alfa Romeo Racing"],
    ["Aston Martin"],
    ["RB"],
    ["Kick Sauber"],
    ["Racing Bulls"],
    ["Audi"],
    ["Cadillac"]
]

RACES = [
    ["Australian Grand Prix"],
    ["Bahrain Grand Prix"],
    ["Chinese Grand Prix"],
    ["Russian Grand Prix"],
    ["Spanish Grand Prix"],
    ["Monaco Grand Prix"],
    ["Canadian Grand Prix"],
    ["European Grand Prix"],
    ["Austrian Grand Prix"],
    ["British Grand Prix"],
    ["Hungarian Grand Prix"],
    ["German Grand Prix"],
    ["Belgian Grand Prix"],
    ["Italian Grand Prix"],
    ["Singapore Grand Prix"],
    ["Malaysian Grand Prix"],
    ["Japanese Grand Prix"],
    ["United States Grand Prix"],
    ["Mexican Grand Prix"],
    ["Brazilian Grand Prix"],
    ["Abu Dhabi Grand Prix"],
    ["Azerbaijan Grand Prix"],
    ["French Grand Prix"],
    ["70th Anniversary Grand Prix"],
    ["Tuscan Grand Prix"],
    ["Eifel Grand Prix"],
    ["Portuguese Grand Prix"],
    ["Styrian Grand Prix"],
    ["Sakhir Grand Prix"],
    ["Turkish Grand Prix"],
    ["Dutch Grand Prix"],
    ["Qatar Grand Prix"],
    ["Saudi Arabian Grand Prix"],
    ["Emilia Romagna Grand Prix"],
    ["Miami Grand Prix"],
    ["São Paulo Grand Prix"],
    ["Las Vegas Grand Prix"],
    ["Mexico City Grand Prix"],
    ["Japanese Grand Prix"],
    ["Australian Grand Prix"],
    ["Spanish Grand Prix"],
    ["Barcelona Grand Prix"]
]

DRIVERS = [
    ["AIT"],  # Jack Aitken
    ["ALO"],  # Fernando Alonso
    ["ALB"],  # Alexander Albon
    ["ANT"],  # Kimi Antonelli
    ["BEA"],  # Oliver Bearman
    ["BOT"],  # Valtteri Bottas
    ["BOR"],  # Gabriel Bortoleto
    ["CAM"],  # Rafael Câmara
    ["COL"],  # Franco Colapinto
    ["DEV"],  # Nyck de Vries
    ["DOO"],  # Jack Doohan
    ["ERI"],  # Marcus Ericsson
    ["FIT"],  # Pietro Fittipaldi
    ["GAS"],  # Pierre Gasly
    ["GIO"],  # Antonio Giovinazzi
    ["GRO"],  # Romain Grosjean
    ["GUT"],  # Esteban Gutiérrez
    ["HAD"],  # Isack Hadjar
    ["HAR"],  # Brendon Hartley
    ["HAM"],  # Lewis Hamilton
    ["HAY"],  # Rio Haryanto
    ["HIR"],
    ["HUL"],  # Nico Hülkenberg
    ["KUB"],  # Robert Kubica
    ["KVY"],  # Daniil Kvyat
    ["LAT"],  # Nicholas Latifi
    ["LAW"],  # Liam Lawson
    ["LEC"],  # Charles Leclerc
    ["LIN"],  # Arvid Lindblad
    ["MAG"],  # Kevin Magnussen
    ["MAS"],  # Felipe Massa
    ["MAZ"],  # Nikita Mazepin
    ["MSC"],  # Mick Schumacher
    ["NAS"],  # Felipe Nasr
    ["NOR"],  # Lando Norris
    ["OCO"],  # Esteban Ocon
    ["PAL"],  # Jolyon Palmer
    ["PER"],  # Sergio Perez
    ["PIA"],  # Oscar Piastri
    ["RAI"],  # Kimi Räikkönen
    ["RIC"],  # Daniel Ricciardo
    ["ROS"],  # Nico Rosberg
    ["RUS"],  # George Russell
    ["SAI"],  # Carlos Sainz
    ["SAR"],  # Logan Sargeant
    ["SIR"],  # Sergey Sirotkin
    ["STR"],  # Lance Stroll
    ["TSU"],  # Yuki Tsunoda
    ["VAN"],  # Stoffel Vandoorne
    ["VER"],  # Max Verstappen
    ["VET"],  # Sebastian Vettel
    ["WEH"],  # Pascal Wehrlein
    ["ZHO"]   # Zhou Guanyu
]

# ENCODE TEAM, DRIVER AND RACE VALUES
encoder = OneHotEncoder(sparse_output=False)
encoded_teams = encoder.fit_transform(TEAMS)
encoded_drivers = encoder.fit_transform(DRIVERS)
encoded_races = encoder.fit_transform(RACES)

# Other names the same team appears under
TEAM_ALIASES = {"Alfa Romeo": "Alfa Romeo Racing"}

def encode(val, type):
    global DRIVERS, RACES, TEAMS, encoded_drivers, encoded_races, encoded_teams

    if type == 'D':
        index = 0
        while index <= len(DRIVERS) - 1:
            if DRIVERS[index][0] == val:
                return encoded_drivers[index]
            index += 1
    elif type == 'R':
        index = 0
        while index <= len(RACES) - 1:
            if RACES[index][0] == val:
                return encoded_races[index]
            index += 1
    elif type == 'T':
        val = TEAM_ALIASES.get(val, val)
        index = 0
        while index <= len(TEAMS) - 1:
            if TEAMS[index][0] == val:
                return encoded_teams[index]
            index += 1
    
    return -1

# The CSV stores one-hot vectors as text, e.g. "[0. 1. 0.]"
def parse_vector(text, length):
    vector = np.array(text.strip('[]').split(), dtype=float)
    if len(vector) != length:
        raise ValueError(f"Expected a vector of length {length}, got: {text}")
    return vector

def flatten(arr1, arr2):
    for n in arr2:
        arr1.append(n)

    return arr1

# -------------------------------
# 1. Prepare training data
# -------------------------------
# X_train = np.array()  # Input features
# y_train = np.array()  # One-hot encoded labels

trainingDf = pd.read_csv('training.csv')

# air_min, air_max = trainingDf["AirTemps"].min(), trainingDf["AirTemps"].max()
# track_min, track_max = trainingDf["TrackTemps"].min(), trainingDf["TrackTemps"].max()

air_min, air_max = 0, 45
track_min, track_max = 0, 70

# Every row and its race result, used to train the network
X_rows = []
y_rows = []

for row in trainingDf.itertuples():
    # -1 means the driver was not found in the race results
    if row.RaceResult == -1:
        continue

    encodedDriver = encode(row.Driver, 'D')
    if isinstance(encodedDriver, int):
        raise ValueError(f"Unknown driver code: {row.Driver}")
    qualiPos = row.QualifyingPosition
    encodedTeam = parse_vector(row.Team, encoded_teams.shape[1])
    encodedRace = parse_vector(row.Race, encoded_races.shape[1])
    year = int(row.Year)
    result = row.RaceResult
    rain = row.Rain
    
    normalizedYear = (year - 2018)/(2026 - 2018)
    qualiPace = round(float(row.QualifyingPace), 2)

    # Temperatures are scaled against the whole dataset
    normalized_airTemp = (row.AirTemps - air_min) / (air_max - air_min)
    normalized_trackTemp = (row.TrackTemps - track_min) / (track_max - track_min)

    # Quali pace is scaled against the rest of the grid for that race
    filtered_df = trainingDf[
        (trainingDf["Race"] == row.Race) &
        (trainingDf["Year"] == row.Year)
    ]

    max_value = round(float(filtered_df["QualifyingPace"].max()), 2)
    min_value = round(float(filtered_df["QualifyingPace"].min()), 2)
    # No qualifying pace recorded: treat as the slowest on the grid
    if np.isnan(qualiPace):
        normalized_qualiPace = 1.0
    elif max_value == min_value:
        normalized_qualiPace = 0.0
    else:
        normalized_qualiPace = (qualiPace - min_value) / (max_value - min_value)

    # print(encodedDriver)
    # print(qualiPos)
    # print(encodedTeam)
    # print(encodedRace)
    # print(normalizedYear)
    # print(normalized_qualiPace)
    # print(result)
    # print(rain)
    # print(normalized_airTemp)
    # print(normalized_trackTemp)

    row = []
    row = flatten(row, encodedDriver)
    row.append(qualiPos)
    row = flatten(row, encodedTeam)
    row = flatten(row, encodedRace)
    row.append(normalizedYear)
    row.append(normalized_qualiPace)
    row.append(rain)
    row.append(normalized_airTemp)
    row.append(normalized_trackTemp)
    print(row)
    X_rows.append(row)
    y_rows.append(result)




X_train = np.array(X_rows, dtype=np.float32)
y_train = np.array(y_rows, dtype=np.float32)

# Each result is a score from 0 (last) to 1 (winner), so there is one output
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),

    layers.Dense(64, activation='relu'),
    layers.Dense(64, activation='relu'),

    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32
)


# -------------------------------
# 2. Create neural network
# -------------------------------

model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),

    layers.Dense(64, activation='relu'),
    layers.Dense(64, activation='relu'),

    layers.Dense(y_train.shape[1], activation='softmax')
])


# -------------------------------
# 3. Compile model
# -------------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# -------------------------------
# 4. Train model
# -------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32
)


# # -------------------------------
# # 5. Evaluate model
# # -------------------------------

# loss, accuracy = model.evaluate(X_test, y_test)

# print(f"Test Loss: {loss}")
# print(f"Test Accuracy: {accuracy}")


# # -------------------------------
# # 6. Make predictions
# # -------------------------------

# predictions = model.predict(X_test)

# predicted_classes = np.argmax(predictions, axis=1)


# # -------------------------------
# # 7. Save model
# # -------------------------------

model.save("training_model")
print("Model saved to training_model")