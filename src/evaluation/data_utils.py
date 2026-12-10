from pathlib import Path

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree
from pyproj import Transformer


COORD_DECIMALS = 5


# ============================================================
# CARGA DE PREDICCIONES
# ============================================================

def load_predictions(
    model,
    variable,
    predictions_dir
):
    """
    Carga las predicciones de un modelo y una variable.

    Modelos:
        rk
        nn
        nn_fe
    """

    if model == "nn_fe":
        filename = f"nn_{variable}_fe_interpolation.csv"
    else:
        filename = f"{model}_{variable}_interpolation.csv"

    filepath = Path(predictions_dir) / filename

    if not filepath.exists():
        raise FileNotFoundError(
            f"No existe el fichero: {filepath}"
        )

    data = pd.read_csv(filepath)

    required_columns = {
        "station_id",
        "lat",
        "lon",
        "year",
        "month",
        "prediction"
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas en {filepath}: {missing}"
        )

    data = data[
        [
            "station_id",
            "lat",
            "lon",
            "year",
            "month",
            "prediction"
        ]
    ].copy()

    numeric_columns = [
        "lat",
        "lon",
        "year",
        "month",
        "prediction"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=numeric_columns
    )

    data["year"] = data["year"].astype(int)
    data["month"] = data["month"].astype(int)

    data["lat"] = data["lat"].round(COORD_DECIMALS)
    data["lon"] = data["lon"].round(COORD_DECIMALS)

    return data


# ============================================================
# CARGA DE OBSERVACIONES REALES
# ============================================================

def load_real_observations(loader, filepath):
    """
    Carga las observaciones reales utilizando SpatialDataLoader.

    El proceso es:
        1. Cargar covariables.
        2. Eliminar duplicados.
        3. Cargar datos climáticos.
        4. Eliminar estaciones con NaN.
        5. Incorporar coordenadas mediante station_id.
        6. Renombrar Longitud y Latitud a lon y lat.

    Devuelve:
        station_id, year, month, value, lon, lat
    """

    # Cargar covariables
    covars = loader.covariate()

    covars = loader.delete_duplicates_in_covariates()

    # Cargar observaciones climáticas
    raw = loader.load_climate_variable(
        filepath=filepath
    )

    # Eliminar estaciones con NaN
    notna = loader.remove_nan_values(raw)

    # Incorporar coordenadas mediante station_id
    data = loader.join_covars(
        notna,
        covars[["station_id", "Longitud", "Latitud"]]
    )

    # Unificar nombres con los CSV de predicciones
    data = data.rename(
        columns={
            "Longitud": "lon",
            "Latitud": "lat"
        }
    )

    required_columns = {
        "station_id",
        "year",
        "month",
        "value",
        "lon",
        "lat"
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas en las observaciones reales: {missing}"
        )

    data = data[
        [
            "station_id",
            "year",
            "month",
            "value",
            "lon",
            "lat"
        ]
    ].copy()

    for column in ["year", "month", "value", "lon", "lat"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=["year", "month", "value", "lon", "lat"]
    )

    data["year"] = data["year"].astype(int)
    data["month"] = data["month"].astype(int)

    data["lon"] = data["lon"].round(COORD_DECIMALS)
    data["lat"] = data["lat"].round(COORD_DECIMALS)

    return data


# ============================================================
# ASOCIACIÓN DE ESTACIONES A PÍXELES
# ============================================================

def assign_nearest_pixel(
    observations,
    predictions,
    max_distance_km=15
):
    """
    Asocia cada estación meteorológica al píxel de predicción
    más cercano.

    Las distancias se calculan en kilómetros usando EPSG:3035.

    Las estaciones que superan max_distance_km se descartan.
    """

    pixels = (
        predictions[["lat", "lon"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if pixels.empty:
        raise ValueError(
            "El fichero de predicciones no contiene píxeles."
        )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:3035",
        always_xy=True
    )

    pixel_x, pixel_y = transformer.transform(
        pixels["lon"].to_numpy(),
        pixels["lat"].to_numpy()
    )

    pixel_coordinates = np.column_stack(
        [pixel_x, pixel_y]
    )

    station_x, station_y = transformer.transform(
        observations["lon"].to_numpy(),
        observations["lat"].to_numpy()
    )

    station_coordinates = np.column_stack(
        [station_x, station_y]
    )

    tree = cKDTree(pixel_coordinates)

    distances, indices = tree.query(
        station_coordinates,
        k=1
    )

    matched = observations.copy()

    matched["pixel_lat"] = (
        pixels.iloc[indices]["lat"].to_numpy()
    )

    matched["pixel_lon"] = (
        pixels.iloc[indices]["lon"].to_numpy()
    )

    matched["distance_km"] = distances / 1000

    matched = matched[
        matched["distance_km"] <= max_distance_km
    ].copy()

    return matched


# ============================================================
# EMPAREJAMIENTO OBSERVACIONES-PREDICCIONES
# ============================================================

def match_observations_predictions(
    observations,
    predictions,
    max_distance_km=15
):
    """
    Empareja las observaciones reales con las predicciones.

    Primero asigna cada estación al píxel más cercano.
    Después realiza el emparejamiento por:
        pixel_lat, pixel_lon, year, month.

    Se permite que varias estaciones estén asociadas al mismo
    píxel. Cada observación de estación se conserva.
    """

    matched_observations = assign_nearest_pixel(
        observations=observations,
        predictions=predictions,
        max_distance_km=max_distance_km
    )

    prediction_data = predictions[
        ["lat", "lon", "year", "month", "prediction"]
    ].copy()

    prediction_data = prediction_data.rename(
        columns={
            "lat": "pixel_lat",
            "lon": "pixel_lon"
        }
    )

    keys = [
        "pixel_lat",
        "pixel_lon",
        "year",
        "month"
    ]

    duplicated = prediction_data.duplicated(
        subset=keys
    )

    if duplicated.any():
        raise ValueError(
            "Hay predicciones duplicadas para un mismo píxel y fecha."
        )

    matched = pd.merge(
        matched_observations,
        prediction_data,
        on=keys,
        how="inner",
        validate="many_to_one"
    )

    matched = matched.rename(
        columns={
            "value": "observed",
            "prediction": "predicted"
        }
    )

    matched["error"] = (
        matched["predicted"] - matched["observed"]
    )

    matched["absolute_error"] = matched["error"].abs()

    matched["squared_error"] = matched["error"] ** 2

    return matched