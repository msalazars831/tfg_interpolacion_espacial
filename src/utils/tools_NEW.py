from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
import numpy as np
import pandas as pd
import os
import joblib
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model as keras_load_model
from models.geostatistical_models.regression_kriging_model_NEW import RegressionKrigingModel

# def load_models_from_disk():
#     """
#     Carga todos los modelos guardados desde los directorios de saved_models.
    
#     Returns:
#     dict: Diccionario con los modelos cargados donde la clave es el nombre del modelo
#           y el valor es el modelo cargado.
#     """
#     import pathlib
    
#     models = {}
    
#     # Rutas a los directorios de modelos
#     base_dir = pathlib.Path(__file__).parent.parent / "models"
#     geostat_dir = base_dir / "geostatistical_models" / "saved_models"
#     cnn_dir = base_dir / "cnn_models" / "saved_tw_models"
    
#     # Cargar modelos geoestadísticos (pickle)
#     if geostat_dir.exists():
#         for pkl_file in geostat_dir.glob("*.pkl"):
#             model_name = f"rk_{pkl_file.stem.split('_')[1]}"
#             models[model_name] = joblib.load(str(pkl_file))
#             print(f"Modelo cargado: {model_name}")
    
#     # Cargar modelos CNN (h5/keras)
#     if cnn_dir.exists():
#         # for h5_file in cnn_dir.glob("*.h5"):
#         #     model_name = f"cnn_{h5_file.stem.split('_')[1]}"
#         #     models[model_name] = keras_load_model(str(h5_file))
#         #     print(f"Modelo cargado: {model_name}")
#         for h5_file in cnn_dir.glob("*.h5"):
#             model_name = h5_file.stem
#             models[model_name] = keras_load_model(str(h5_file))
#             print(f"Modelo cargado: {model_name}")
    
#     return models


def load_models_from_disk(geostat_dir: str, nn_dir: str, nn_dir_fe=None):
    """
    Carga los modelos guardados en los directorios especificados.

    Parameters
    ----------
    geostat_dir : str
        Ruta al directorio donde están guardados los modelos
        geoestadísticos (.pkl).

    nn_dir : str
        Ruta al directorio donde están guardados los modelos NN (.h5).

    nn_dir_fe : str
        Ruta al directorio donde están guardados los modelos NN con épocas fijas (.h5).

    Returns
    -------
    dict
        Diccionario con los modelos cargados.
    """
    import pathlib

    models = {}

    # Convertir las rutas recibidas a objetos Path
    geostat_dir = pathlib.Path(geostat_dir)
    nn_dir = pathlib.Path(nn_dir)
    if nn_dir_fe is not None:
        nn_dir_fe = pathlib.Path(nn_dir_fe)

    # Cargar modelos geoestadísticos (pickle)
    if geostat_dir.exists():
        for pkl_file in geostat_dir.glob("*.pkl"):
            model_name = f"rk_{pkl_file.stem.split('_')[1]}"
            models[model_name] = joblib.load(str(pkl_file))
            print(f"Modelo cargado: {model_name}")

    # Cargar modelos NN
    if nn_dir.exists():
        for h5_file in nn_dir.glob("*.h5"):
            model_name = h5_file.stem
            models[model_name] = keras_load_model(str(h5_file))
            print(f"Modelo cargado: {model_name}")

    # Cargar modelos NN con epocas fijas si se proporciona el directorio
    if nn_dir_fe is not None and nn_dir_fe.exists():
        for h5_file in nn_dir_fe.glob("*.h5"):
            model_name = h5_file.stem
            models[model_name] = keras_load_model(str(h5_file))
            print(f"Modelo cargado: {model_name}")

    return models

def save_model(model, output_dir, model_name):
    os.makedirs(output_dir, exist_ok=True)
    
    # Detectar tipo de modelo
    if hasattr(model, 'save'):  # Modelos de Keras/TensorFlow
        file_path = os.path.join(output_dir, f"{model_name}.h5")
        model.save(file_path)
    else:  # Modelos de scikit-learn u otros
        file_path = os.path.join(output_dir, f"{model_name}.pkl")
        joblib.dump(model, file_path)
    
    print(f"Modelo guardado en: {file_path}")
    return file_path

def cross_validate_loo(model, X, y, coords, months, station_ids):
    """Leave out one station per fold and score all observations of that station."""

    X = np.asarray(X)
    y = np.asarray(y)
    coords = np.asarray(coords)
    months = np.asarray(months)
    station_ids = np.asarray(station_ids)

    if (
        X.ndim != 2
        or y.ndim != 1
        or len(X) != len(y)
        or coords.shape != (len(y), 2)
    ):
        raise ValueError("X, y y coords deben tener el mismo número de muestras.")
    if months.ndim != 1 or len(months) != len(X):
        raise ValueError("Debe haber un mes por cada muestra.")
    if station_ids.ndim != 1 or len(station_ids) != len(X):
        raise ValueError("Debe haber un identificador de estación por muestra.")
    if pd.isna(station_ids).any():
        raise ValueError("Los identificadores de estación no pueden estar vacíos.")
    if len(pd.unique(station_ids)) < 2:
        raise ValueError("Se necesitan al menos dos estaciones para validar.")

    logo = LeaveOneGroupOut()
    errors = []
    y_true_all = []
    y_pred_all = []

    for train_idx, test_idx in logo.split(X, y, groups=station_ids):

        # Separamos conjuntos de entrenamiento y test
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        coords_train, coords_test = coords[train_idx], coords[test_idx]
        months_train, months_test = months[train_idx], months[test_idx]
        station_ids_train = station_ids[train_idx]

        # Normalización usando solo el conjunto de entrenamiento
        x_scaler = StandardScaler()
        X_train_norm = x_scaler.fit_transform(X_train)
        X_test_norm = x_scaler.transform(X_test)

        coords_scaler = StandardScaler()
        coords_train_norm = coords_scaler.fit_transform(coords_train)
        coords_test_norm = coords_scaler.transform(coords_test)

        # Ajustamos el modelo
        model.fit(
            X_train_norm,
            y_train,
            coords_train_norm,
            months_train,
            station_ids_train
        )

        # Predecimos para el conjunto de test
        y_pred = np.asarray(
            model.predict(X_test_norm, coords_test_norm, months_test)
        ).ravel()
        y_test = y_test.ravel()

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        errors.extend(y_pred - y_test)

    errors = np.array(errors)

    return {
        "rmse": np.sqrt(np.mean(errors**2)),
        "mae": np.mean(np.abs(errors)),
        "bias": np.mean(errors),
        "r2": r2_score(y_true_all, y_pred_all)
    }


def cross_validate_group_kfold(
    X,
    y,
    coords,
    months,
    station_ids,
    months_sen_cos=None
):
    """Valida con cinco folds y mantiene todas las filas de cada estación juntas."""

    X = np.asarray(X)
    y = np.asarray(y)
    coords = np.asarray(coords)
    months = np.asarray(months)
    station_ids = np.asarray(station_ids)
    if months_sen_cos is not None:
        months_sen_cos = np.asarray(months_sen_cos)

    if (
        X.ndim != 2
        or y.ndim != 1
        or len(X) != len(y)
        or coords.shape != (len(y), 2)
    ):
        raise ValueError("X, y y coords deben tener el mismo número de muestras.")
    if months.ndim != 1 or len(months) != len(X):
        raise ValueError("Debe haber un mes por cada muestra.")
    if station_ids.ndim != 1 or len(station_ids) != len(X):
        raise ValueError("Debe haber un identificador de estación por cada muestra.")
    if pd.isna(station_ids).any():
        raise ValueError("Los identificadores de estación no pueden estar vacíos.")
    if months_sen_cos is not None and (
        months_sen_cos.ndim != 2
        or len(months_sen_cos) != len(X)
    ):
        raise ValueError(
            "Las características adicionales deben tener una fila por muestra."
        )
    if len(pd.unique(station_ids)) < 5:
        raise ValueError("Se necesitan al menos cinco estaciones para usar 5 folds.")

    group_kfold = GroupKFold(n_splits=5)
    errors = []
    y_true_all = []
    y_pred_all = []

    for train_idx, test_idx in group_kfold.split(X, y, groups=station_ids):
        X_train, X_test = X[train_idx], X[test_idx]
        if months_sen_cos is not None:
            months_sen_cos_train = months_sen_cos[train_idx]
            months_sen_cos_test = months_sen_cos[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        coords_train, coords_test = coords[train_idx], coords[test_idx]
        months_train, months_test = months[train_idx], months[test_idx]
        station_ids_train = station_ids[train_idx]

        x_scaler = StandardScaler()
        X_train_norm = x_scaler.fit_transform(X_train)
        X_test_norm = x_scaler.transform(X_test)
        if months_sen_cos is not None:
            X_train_norm = np.column_stack((X_train_norm, months_sen_cos_train))
            X_test_norm = np.column_stack((X_test_norm, months_sen_cos_test))

        coords_scaler = StandardScaler()
        coords_train_norm = coords_scaler.fit_transform(coords_train)
        coords_test_norm = coords_scaler.transform(coords_test)

        model = RegressionKrigingModel()
        model.fit(
            X_train_norm,
            y_train,
            coords_train_norm,
            months_train,
            station_ids_train
        )
        y_pred = np.asarray(
            model.predict(X_test_norm, coords_test_norm, months_test)
        ).ravel()
        y_test = y_test.ravel()

        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        errors.extend(y_pred - y_test)

    errors = np.asarray(errors)
    return {
        "rmse": np.sqrt(np.mean(errors**2)),
        "mae": np.mean(np.abs(errors)),
        "bias": np.mean(errors),
        "r2": r2_score(y_true_all, y_pred_all)
    }


def cross_validate(model, X, y, cv=5):
    """
    Realiza validación cruzada para un modelo dado.

    Parameters:
    model: El modelo a evaluar.
    X: Características de entrada.
    y: Etiquetas de salida.
    cv: Número de folds para la validación cruzada.

    Returns:
    scores: Lista de puntuaciones obtenidas en cada fold.
    """
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(model, X, y, cv=cv)
    return scores

def compare_stations(climate_df, covariates_df, id_col="station_id"):
    """
    Compara estaciones entre dos datasets
    
    Devuelve:
    - estaciones en ambos
    - solo en climate_df
    - solo en covariates_df
    """

    # asegurar mismo formato
    s1 = climate_df[id_col].astype(str).str.strip()
    s2 = covariates_df[id_col].astype(str).str.strip()

    set1 = set(s1)
    set2 = set(s2)

    in_both = set1 & set2
    only_climate = set1 - set2
    only_covariates = set2 - set1

    print("RESUMEN number of stations in each dataset")
    print(f"Total stations in climate dataset: {len(set1)}")
    print(f"Total stations in covariates dataset: {len(set2)}")
    print(f"Intersection: {len(in_both)}")
    print(f"Stations only in climate dataset: {len(only_climate)}")
    print(f"Stations only in covariates dataset: {len(only_covariates)}")

    return {
        "in_both": in_both,
        "only_climate": only_climate,
        "only_covariates": only_covariates
    }

def detect_duplicates_and_nans(covars):
    # Identificar estaciones con coordenadas duplicadas
    duplicados = covars[covars.duplicated(subset=['Longitud', 'Latitud'], keep=False)]
    # Mostrar información sobre duplicados
    if not duplicados.empty:
        print(f"Número total de filas duplicadas: {len(duplicados)}")
        print(f"Número de coordenadas únicas duplicadas: {duplicados[['Longitud', 'Latitud']].drop_duplicates().shape[0]}")
        
        # Agrupar por coordenadas y contar ocurrencias
        coord_counts = duplicados.groupby(['Longitud', 'Latitud']).size().reset_index(name='count')
        print("\nCoordenadas duplicadas y número de estaciones por coordenada:")
        for _, row in coord_counts.iterrows():
            print(f"  Longitud: {row['Longitud']}, Latitud: {row['Latitud']} -> {row['count']} estaciones")
        
        # Mostrar las estaciones específicas duplicadas
        print("\nEstaciones con coordenadas duplicadas:")
        for _, group in duplicados.groupby(['Longitud', 'Latitud']):
            print(f"  Coordenadas ({group['Longitud'].iloc[0]}, {group['Latitud'].iloc[0]}):")
            for idx, station in group.iterrows():
                details = ", ".join([f"{col}: {station[col]}" for col in group.columns])
                print(f"    Estación {idx}: {details}")
            print()
    else:
        print("No se encontraron coordenadas duplicadas.")
    # Hay 46 estaciones con coordenadas duplicadas, lo que puede causar problemas en el ajuste del variograma. 
    # Se deben revisar y corregir estas estaciones antes de proceder con el análisis.