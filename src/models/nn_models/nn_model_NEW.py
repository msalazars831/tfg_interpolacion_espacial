import time

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from tensorflow import keras # type: ignore
from tensorflow.keras import layers, regularizers # type: ignore


# -------------------------
# MODELO
# -------------------------
def build_model(input_dim, units=64, dropout_rate=0.3, lr=0.001, l2_lambda=0.001):

    model = keras.Sequential([
        layers.Dense(
            units,
            input_shape=(input_dim,),
            kernel_regularizer=regularizers.l2(l2_lambda)
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(1)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"]
    )

    return model


# -------------------------
# ENTRENAMIENTO
# -------------------------
# def train_model(
#     model,
#     x_train,
#     y_train,
#     epochs=200,
#     batch_size=32
# ):
#     early_stop = keras.callbacks.EarlyStopping(
#         monitor="val_loss",
#         patience=20,
#         restore_best_weights=True
#     )

#     history = model.fit(
#         x_train,
#         y_train,
#         epochs=epochs,
#         batch_size=batch_size,
#         validation_split=0.2,
#         verbose=0,
#         callbacks=[early_stop]
#     )

#     val_mae = np.min(history.history["val_mae"])
#     best_epoch = (np.argmin(history.history["val_loss"]) + 1)
#     return model, best_epoch

def train_model(
    model,
    x_train,
    y_train,
    station_ids,
    epochs=200,
    batch_size=32,
    validation_size=0.2
):
    # Separación interna por estaciones
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=42
    )

    train_idx, val_idx = next(gss.split(x_train, y_train, groups=station_ids))

    x_covariates = x_train[:, :-2]
    month_features = x_train[:, -2:]

    # Normalizacion de las covariables espaciales y temporales (sin meses)
    scaler = StandardScaler()
    x_train_covariates = scaler.fit_transform(x_covariates[train_idx])
    x_val_covariates = scaler.transform(x_covariates[val_idx])

    x_train_internal = np.column_stack((x_train_covariates, month_features[train_idx]))
    y_train_internal = y_train[train_idx]

    x_val = np.column_stack((x_val_covariates, month_features[val_idx]))
    y_val = y_train[val_idx]

    # Early Stopping
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    )

    history = model.fit(
        x_train_internal,
        y_train_internal,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        verbose=0,
        callbacks=[early_stop]
    )

    # Métricas con los mejores pesos restaurados
    val_loss, val_mae = model.evaluate(
        x_val,
        y_val,
        verbose=0
    )

    best_epoch = np.argmin(history.history["val_loss"]) + 1

    return model, val_mae, best_epoch, scaler.mean_.copy(), scaler.scale_.copy()


# --------------------------------
# PREPARAR DATOS DE ENTRENAMIENTO
# --------------------------------
def _prepare_training_data(obs_coVar, obs, varFilter):
    obs = obs.copy()
    obs_coVar = obs_coVar.copy()
    obs.columns = obs.columns.str.strip()
    obs_coVar.columns = obs_coVar.columns.str.strip()

    missing_month_features = [
        column
        for column in ("month_sin", "month_cos")
        if column not in obs.columns
    ]
    if missing_month_features:
        if "month" not in obs.columns:
            raise ValueError(
                "obs debe contener month o las columnas month_sin y month_cos."
            )
        if "month_sin" not in obs.columns:
            obs["month_sin"] = np.sin(
                2 * np.pi * (obs["month"] - 1) / 12
            )
        if "month_cos" not in obs.columns:
            obs["month_cos"] = np.cos(
                2 * np.pi * (obs["month"] - 1) / 12
            )

    feature_columns = list(dict.fromkeys(
        [*varFilter, "year", "month_sin", "month_cos"]
    ))
    df_join = obs.merge(obs_coVar, on="station_id", how="inner")

    required_columns = ["value", *feature_columns]
    df_train = df_join.dropna(subset=required_columns)
    if df_train.empty:
        raise ValueError("No hay filas completas para entrenar el modelo.")

    return df_train, feature_columns

# --------------------------------
# FUNCIÓN PARA VALIDACIÓN CRUZADA
# --------------------------------
def cross_validate_model(obs_coVar, obs, varFilter, n_splits=5):
    """Evalúa el entrenamiento con folds separados por estación."""

    df_train, feature_columns = _prepare_training_data(obs_coVar, obs, varFilter)

    x_frame = df_train[feature_columns]
    month_features = x_frame[["month_sin", "month_cos"]].to_numpy(dtype=float)
    x_covariates = x_frame.drop(columns=["month_sin", "month_cos"]).to_numpy(dtype=float)

    y = df_train["value"].to_numpy(dtype=float)
    station_ids = df_train["station_id"].to_numpy()

    cv = GroupKFold(n_splits=n_splits)
    mae_scores = []
    rmse_scores = []
    bias_scores = []
    r2_scores = []
    epochs = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(x_covariates, y, groups=station_ids),
        start=1
    ):
        # -------------------------
        # Entrenamiento del modelo
        # -------------------------
        x_train = np.column_stack((x_covariates[train_idx], month_features[train_idx]))

        model = build_model(x_train.shape[1])
        model, val_mae, best_epoch, mean, std = train_model(
            model, x_train, y[train_idx], station_ids[train_idx]
        )
        epochs.append(best_epoch)

        # ----------------------------------------------
        # Evaluacion del modelo en el conjunto de prueba
        # ----------------------------------------------
        x_test_cov = (x_covariates[test_idx] - mean) / std
        x_test = np.column_stack((x_test_cov, month_features[test_idx]))

        predictions = model.predict(x_test, verbose=0).ravel()

        mae = mean_absolute_error(y[test_idx], predictions)
        rmse = np.sqrt(mean_squared_error(y[test_idx], predictions))
        bias = np.mean(predictions - y[test_idx])
        r2 = r2_score(y[test_idx], predictions)

        mae_scores.append(mae)
        rmse_scores.append(rmse)
        bias_scores.append(bias)
        r2_scores.append(r2)

        print(
            f"Fold {fold}: MAE={mae:.3f}, RMSE={rmse:.3f}, "
            f"Bias={bias:.3f}, R²={r2:.3f}"
        )

    return {
        "mae": np.asarray(mae_scores),
        "rmse": np.asarray(rmse_scores),
        "bias": np.asarray(bias_scores),
        "r2": np.asarray(r2_scores),
        "epochs": np.asarray(epochs)
    }

# -------------------------
# FUNCIÓN PRINCIPAL
# -------------------------
def run_model(obs_coVar, obs, varFilter):

    start_time = time.time()

    df_train, feature_columns = _prepare_training_data(obs_coVar, obs, varFilter)

    x_frame = df_train[feature_columns]
    month_features = x_frame[["month_sin", "month_cos"]].to_numpy(dtype=float)
    x_covariates = x_frame.drop(columns=["month_sin", "month_cos"]).to_numpy(dtype=float)
    
    y_train = df_train["value"].to_numpy(dtype=float)
    station_ids = df_train["station_id"].to_numpy()

    x_train = np.column_stack((x_covariates, month_features))

    # Construir y entrenar el modelo
    model = build_model(x_train.shape[1])
    model, val_mae, best_epoch, mean, std = train_model(
        model, x_train, y_train, station_ids
    )

    print(
        f"Modelo entrenado con {len(x_train)} filas. "
        f"Val MAE: {val_mae:.3f}. "
        f"Mejor época: {best_epoch}"
    )

    end_time = time.time()
    total_time = end_time - start_time

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO FINALIZADO")
    print("=" * 60)

    print(
        f"Tiempo total de ejecución: "
        f"{total_time:.2f} segundos"
    )

    return model, mean, std




# -------------------------------------------------------
# Funciones para entrenamiento con numero de epocas fijas 
# -------------------------------------------------------

# ------------------------------
# ENTRENAMIENTO CON ÉPOCAS FIJAS
# ------------------------------
def train_model_fixed_epochs(
    model,
    x_train,
    y_train,
    epochs,
    batch_size=32
):
    # No contiene EarlyStopping, ya que se entrena con un número fijo de épocas.
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=0
    )

    return model

# -------------------------
# FUNCIÓN PRINCIPAL CON ÉPOCAS FIJAS
# -------------------------
def run_model_fixed_epochs(
    obs_coVar,
    obs,
    varFilter,
    epochs,
    batch_size=32
):

    start_time = time.time()

    # Preparar los datos
    df_train, feature_columns = _prepare_training_data(obs_coVar, obs, varFilter)

    x_frame = df_train[feature_columns]
    month_features = x_frame[["month_sin", "month_cos"]].to_numpy(dtype=float)
    x_covariates = x_frame.drop(columns=["month_sin", "month_cos"]).to_numpy(dtype=float)

    y_train = df_train["value"].to_numpy(dtype=float)

    # Normalizar las covariables espaciales y temporales
    scaler = StandardScaler()

    x_covariates = scaler.fit_transform(x_covariates)
    mean = scaler.mean_.copy()
    std = scaler.scale_.copy()

    # Incorporar las variables cíclicas sin normalizarlas
    x_train = np.column_stack((x_covariates, month_features))

    # Crear y entrenar el modelo desde cero
    model = build_model(x_train.shape[1])

    model = train_model_fixed_epochs(model, x_train, y_train, epochs=epochs, batch_size=batch_size)

    # Información del entrenamiento
    print(
        f"Modelo entrenado con {len(x_train)} filas "
        f"y {epochs} épocas."
    )

    end_time = time.time()
    total_time = end_time - start_time

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO DEFINITIVO FINALIZADO")
    print("=" * 60)

    print(
        f"Tiempo total de ejecución: "
        f"{total_time:.2f} segundos"
    )

    return model, mean, std



