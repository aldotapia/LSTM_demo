import random
import pandas as pd
import numpy as np
import keras
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib
import keras_tuner as kt
import tensorflow as tf
from src.metrics import nse, kge
from src.et import get_priestley_taylor_pet, get_esa

pd.options.mode.chained_assignment = None  # default='warn'

##################################
### Define path and parameters ###
##################################

input_path = "data/06191500_lump_cida_forcing_leap.txt"
target_path = "data/06191500_streamflow_qc.txt"

# Parameters for the experiment (overridden by Quarto execute params)
exp_name = "hp_run"  # any alphanumeric name
kt_exp_name = "lstm_kt_experiment"  # name for the keras tuner experiment

feature_names = [
    "dayl(s)",
    "prcp(mm/day)",
    "srad(W/m2)",
    "swe(mm)",
    "tmax(C)",
    "tmin(C)",
    "vp(Pa)",
]
base_features_mask = "1110111"
# Feature engineering options
pet = True  # boolean to include PET calculation
rh = True  # boolean to include RH calculation
# Data normalization options
norm = True  # boolean to include normalization
norm_technique = "standard"  # choose between 'standard' or 'minmax'
# Data split options
train_ratio = 0.7  # proportion of data for training, normally between 0.7 and 0.9
validation_split = (
    0.2  # proportion of training data for validation, normally between 0.1 and 0.3
)
# Model training options
seq_len = 180  # days of sequence length used for modeling streamflow
batch_size = 8  # batch size for model training
epochs = 40  # number of epochs for model training
# loss function and metrics
loss_fn = "mse"  # loss functions, either 'mse' or 'mae'
metrics = "mae"  # choose between 'mae' or 'mse'
# Regularization options
patience_early_stopping = 8  # patience for early stopping, if you don't want it, set to a high number like epochs
patience_reduce_lr = 3  # patience for reducing learning rate, if you don't want it, set to a high number like epochs
factor_reduce_lr = 0.5  # factor to reduce learning rate

metrics = [metrics]

# Base features selection
vars = [
    "dayl(s)",
    "prcp(mm/day)",
    "srad(W/m2)",
    "swe(mm)",
    "tmax(C)",
    "tmin(C)",
    "vp(Pa)",
]

selected_features = []
for i, char in enumerate(base_features_mask):
    if char == "1":
        selected_features.append(vars[i])

####################################
### Useful functions and classes ###
####################################


class DataGenerator(keras.utils.Sequence):
    """
    Class to generate data for Keras models. It returns sequences of data for LSTM training.

    For testing, you can return date indexes along with the data by setting date_index=True.
    """

    def __init__(
        self,
        data,
        feature_cols,
        target_col,
        sequence_length=30,
        batch_size=32,
        shuffle=True,
        date_index=False,
    ):
        self.data = data
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.data) - self.sequence_length)
        self.on_epoch_end()
        self.date_index = date_index

    def __len__(self):
        return int(np.floor(len(self.indexes) / self.batch_size))

    def __getitem__(self, index):
        batch_indexes = self.indexes[
            index * self.batch_size : (index + 1) * self.batch_size
        ]
        if self.date_index:
            X, y, dates = self.__data_generation(batch_indexes)
            return X, y, dates
        else:
            X, y = self.__data_generation(batch_indexes)
            return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __data_generation(self, batch_indexes):
        X = np.empty((self.batch_size, self.sequence_length, len(self.feature_cols)))
        y = np.empty((self.batch_size, 1))
        dates = np.empty((self.batch_size,), dtype="datetime64[ns]")

        for i, idx in enumerate(batch_indexes):
            X[i] = (
                self.data[self.feature_cols]
                .iloc[idx : idx + self.sequence_length]
                .values
            )
            y[i] = self.data[self.target_col].iloc[idx + self.sequence_length]

            if self.date_index:
                dates[i] = self.data.index[idx + self.sequence_length]

        if self.date_index:
            return X, np.log10(y + 1e-6), dates
        return X, np.log10(y + 1e-6)


# random seed for reproducibility
def set_seeds(seed=42):
    """
    Set seeds for reproducibility.
    """
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


def build_model(hp):
    """
    Build and compile a Keras model with hyperparameters from Keras Tuner.
    """
    # Hyperparameters to tune
    lstm_units = hp.Int("lstm_units", min_value=4, max_value=64, step=4)
    lstm_activation = hp.Choice("lstm_activation", values=["tanh", "relu"])
    lstm_dropout = hp.Float("lstm_dropout", min_value=0.0, max_value=0.2, step=0.1)
    dense_units = hp.Int("dense_units", min_value=4, max_value=64, step=4)
    dense_units2 = hp.Int("dense_units2", min_value=4, max_value=64, step=4)
    lr = hp.Float("lr", min_value=1e-4, max_value=1e-2, sampling="log")

    # Set seeds
    set_seeds(42)

    # Build model
    model = keras.Sequential(
        [
            keras.layers.InputLayer(shape=(seq_len, len(selected_features))),
            keras.layers.LSTM(
                lstm_units, activation=lstm_activation, dropout=lstm_dropout
            ),
            keras.layers.Dense(dense_units, activation="relu"),
            keras.layers.Dense(dense_units2, activation="relu"),
            keras.layers.Dense(1, activation="linear"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr), loss=loss_fn, metrics=metrics
    )

    return model


###################################
### Data loading and processing ###
###################################


if isinstance(metrics, str):
    metrics = [metrics]

input_df = pd.read_csv(input_path, skiprows=3, delim_whitespace=True)
others = pd.read_table(
    input_path, skiprows=0, delim_whitespace=True, nrows=3, header=None
)
lat = others.to_dict()[0][0]
elev = others.to_dict()[0][1]
area = others.to_dict()[0][2]
target_df = pd.read_csv(target_path, skiprows=3, delim_whitespace=True, header=None)

input_df.columns = [
    "year",
    "month",
    "day",
    "Hr",
    "dayl(s)",
    "prcp(mm/day)",
    "srad(W/m2)",
    "swe(mm)",
    "tmax(C)",
    "tmin(C)",
    "vp(Pa)",
]
target_df.columns = ["gauge_id", "year", "month", "day", "discharge(cfs)", "quality"]
input_df["date"] = pd.to_datetime(input_df[["year", "month", "day"]])
target_df["date"] = pd.to_datetime(target_df[["year", "month", "day"]])
input_df["julian_day"] = input_df["date"].dt.dayofyear

target_df["discharge(cfs)"] = target_df["discharge(cfs)"].apply(
    lambda x: x if x >= 0 else np.nan
)

if pet:
    input_df["pet(mm)"] = get_priestley_taylor_pet(
        t_max=input_df["tmax(C)"].values,
        t_min=input_df["tmin(C)"].values,
        r_s=input_df["srad(W/m2)"],
        dayl=input_df["dayl(s)"].values,
        j=input_df["julian_day"].values,
        lat=lat,
        elev=elev,
    ).values

if rh:
    esa = get_esa((input_df["tmax(C)"].values + input_df["tmin(C)"].values) / 2)
    input_df["rh(%)"] = ((input_df["vp(Pa)"] / 1000) / esa) * 100
    input_df["rh(%)"] = input_df["rh(%)"].clip(0, 100)

target_df["discharge(mm)"] = (
    target_df["discharge(cfs)"] * 0.0283168 * 3600 * 24 * 1000 / (area)
)

df = pd.merge(input_df, target_df[["date", "discharge(mm)"]], on="date", how="inner")
df = df.dropna()

if pet and "pet(mm)" not in selected_features:
    selected_features.append("pet(mm)")
if rh and "rh(%)" not in selected_features:
    selected_features.append("rh(%)")

df = df.loc[:, selected_features + ["date", "discharge(mm)"]]
df = df.set_index("date")

train_size = int(len(df) * train_ratio)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

test_df.to_csv(f"out/{exp_name}_test.csv")
train_df.to_csv(f"out/{exp_name}_train.csv")

if norm:
    if norm_technique == "minmax":
        scaler = MinMaxScaler()
    elif norm_technique == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError("norm_technique must be either 'minmax' or 'standard'")

    train_df[selected_features] = scaler.fit_transform(train_df[selected_features])
    test_df[selected_features] = scaler.transform(test_df[selected_features])
    train_df.to_csv(f"out/{exp_name}_train_norm.csv")
    test_df.to_csv(f"out/{exp_name}_test_norm.csv")

    joblib.dump(scaler, f"out/{exp_name}_scaler.joblib")

val_df = train_df.sample(frac=validation_split, random_state=42)
train_df = train_df.drop(val_df.index)

#############################
### Hyperparameter tuning ###
#############################

train_generator = DataGenerator(
    train_df,
    feature_cols=selected_features,
    target_col="discharge(mm)",
    sequence_length=seq_len,
    batch_size=batch_size,
)

val_generator = DataGenerator(
    val_df,
    feature_cols=selected_features,
    target_col="discharge(mm)",
    sequence_length=seq_len,
    batch_size=batch_size,
    shuffle=False,
)


# Initialize the tuner
tuner = kt.Hyperband(
    build_model,
    objective="val_loss",
    max_epochs=epochs,
    factor=3,
    directory="out/keras_tuner",
    project_name=kt_exp_name,
)

# Search for best hyperparameters
tuner.search(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_early_stopping,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=factor_reduce_lr, patience=patience_reduce_lr
        ),
    ],
    verbose=1,
)

# Get the best hyperparameters
best_hps = tuner.get_best_hyperparameters(num_trials=73)[0]

print("\nBest hyperparameters:")
print(f"LSTM units: {best_hps.get('lstm_units')}")
print(f"LSTM activation: {best_hps.get('lstm_activation')}")
print(f"LSTM dropout: {best_hps.get('lstm_dropout')}")
print(f"Dense units: {best_hps.get('dense_units')}")
print(f"Dense units 2: {best_hps.get('dense_units2')}")
print(f"Learning rate: {best_hps.get('lr')}")


############################
### Evaluate best model  ###
############################

# Build and train the best model
best_model = tuner.hypermodel.build(best_hps)
history_best = best_model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    verbose=1,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_early_stopping,
            restore_best_weights=True,
        )
    ],
)

test_generator = DataGenerator(
    test_df,
    feature_cols=test_df.columns[:-1],
    target_col="discharge(mm)",
    sequence_length=seq_len,
    batch_size=512,
    shuffle=False,
    date_index=True,
)

predictions = []
true_values = []

dates = []

for X_batch, y_batch, dates_batch in test_generator:
    true_values.extend(y_batch.flatten())
    dates.extend(dates_batch)
    batch_predictions = best_model.predict(X_batch, verbose=0)
    predictions.extend(batch_predictions.flatten())

true_values = np.array(true_values)
predictions = np.array(predictions)
true_values_exp = 10**true_values - 1e-6
predictions_exp = 10**predictions - 1e-6

# Metrics
nse_value = nse(true_values_exp, predictions_exp)
kge_value, alpha, beta, cor = kge(true_values_exp, predictions_exp)
print(f"NSE: {nse_value:.4f}")
print(f"KGE: {kge_value:.4f}")
print(f"KGE components - alpha: {alpha:.4f}, beta: {beta:.4f}, r: {cor:.4f}")
