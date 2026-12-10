import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from evaluation.evaluator import Evaluator

from data_reader.spatial_data_loader_NEW import SpatialDataLoader
from utils.tools_NEW import load_models_from_disk

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False


if __name__ == "__main__":

    # =========================================================
    # 1. LOAD FULL MESH
    # =========================================================

    loader = SpatialDataLoader(master_path="data/Master.txt",
                                 covariates_path="data/coVariables.csv")

    # malla, coords_malla, X_malla, station_ids_malla = loader.load_full_mesh()
    malla = loader.load_full_mesh()
    # columnas malla: [station_id, Longitud, Latitud, ..., hcurv, curv] 1 fila por estación
    temp = loader.generate_temporal_range(first_year=1951, first_month=1, last_year=2025, last_month=9)
    # columnas temp: [year, month]
    temp_sin_cos = loader.add_monthly_sin_cos(temp)
    # columnas temp_sin_cos: [year, month, month_sin, month_cos]



    # =========================================================
    # 2. LOAD MEAN AND STD FOR NORMALIZATION - RK MODELS
    # =========================================================
    rk_model_stats_path = "src/models/geostatistical_models/saved_models_NEW/model_stats.json"
    with open(rk_model_stats_path, "r", encoding="utf-8") as f:
        rk_model_stats = json.load(f)
    
    for model_name, stats in rk_model_stats.items():
        stats["mean_X"] = np.asarray(stats["mean_X"], dtype=float)
        stats["std_X"] = np.asarray(stats["std_X"], dtype=float)
        stats["mean_coords"] = np.asarray(stats["mean_coords"], dtype=float)
        stats["std_coords"] = np.asarray(stats["std_coords"], dtype=float)


    
    # =========================================================
    # 3. LOAD MEAN AND STD FOR NORMALIZATION - NN MODELS
    # =========================================================
    nn_model_stats_path = "src/models/nn_models/saved_models_NEW/model_stats.json"
    with open(nn_model_stats_path, "r", encoding="utf-8") as f:
        nn_model_stats = json.load(f)

    for model_name, stats in nn_model_stats.items():
        stats["mean"] = np.asarray(stats["mean"], dtype=float)
        stats["std"] = np.asarray(stats["std"], dtype=float)



    # ==========================================================================
    # 4. LOAD MEAN AND STD FOR NORMALIZATION - NN MODELS WITH FIXED EPOCHS
    # ==========================================================================
    nn_fe_model_stats_path = "src/models/nn_models/saved_models_NEW_fe/model_stats.json"
    with open(nn_fe_model_stats_path, "r", encoding="utf-8") as f:
        nn_fe_model_stats = json.load(f)

    for model_name, stats in nn_fe_model_stats.items():
        stats["mean"] = np.asarray(stats["mean"], dtype=float)
        stats["std"] = np.asarray(stats["std"], dtype=float)



    # =========================================================
    # 5. LOAD MODELS
    # =========================================================

    models = load_models_from_disk(geostat_dir="src/models/geostatistical_models/saved_models_NEW", 
                                   nn_dir="src/models/nn_models/saved_models_NEW",
                                   nn_dir_fe="src/models/nn_models/saved_models_NEW_fe")


    
    # =========================================================
    # 6. RUN INTERPOLATION
    # =========================================================

    # ---------------------------------------------------------
    # 6.1. PREPARAR VARIABLES ESTÁTICAS
    # ---------------------------------------------------------

    # Columnas de las variables estáticas
    static_cols = [col for col in malla.columns if col != "station_id"]

    # Variables de entrada para RK:
    # Se excluyen station_id, Longitud y Latitud.
    rk_feature_cols = [col for col in malla.columns if col not in ["station_id", "Longitud", "Latitud"]]

    # Variables de entrada para NN y NN_FE:
    # Se excluye station_id, pero se mantienen las coordenadas.
    nn_feature_cols = [col for col in malla.columns if col != "station_id"]

    # Convertir a NumPy para evitar operaciones repetidas con pandas
    X_rk_static = malla[rk_feature_cols].to_numpy(dtype=float)
    X_nn_static = malla[nn_feature_cols].to_numpy(dtype=float)

    # Coordenadas de las estaciones
    coords_malla = malla[["Longitud", "Latitud"]].to_numpy(dtype=float)

    n_stations = len(malla)

    # ---------------------------------------------------------
    # 6.2. PREPARAR RESULTADOS
    # ---------------------------------------------------------

    # Un diccionario con las predicciones de cada modelo
    all_results = {}

    # Almacenamiento temporal de las predicciones
    predictions = {model_name: [] for model_name in models}

    # Almacenamiento de las variables temporales
    years_results = []
    months_results = []

    # Coordenadas y station_id repetidos para cada combinación
    # de año y mes
    station_ids_results = []
    lat_results = []
    lon_results = []


    # ---------------------------------------------------------
    # 6.3. ITERAR SOBRE AÑOS Y MESES
    # ---------------------------------------------------------

    for temporal in temp_sin_cos.itertuples(index=False):

        year = temporal.year
        month = temporal.month
        month_sin = temporal.month_sin
        month_cos = temporal.month_cos

        print(f"Interpolating year={year}, month={month}")

        # Variables temporales para todas las estaciones
        year_col = np.full((n_stations, 1), year)

        month_sin_cos = np.tile([month_sin, month_cos], (n_stations, 1))

        month_array = np.full(n_stations, month)

        # -----------------------------------------------------
        # 6.4. PREPARAR ENTRADAS Y PREDECIR CON CADA MODELO
        # -----------------------------------------------------

        for model_name, model in models.items():

            # ================================================
            # REGRESSION KRIGING
            # ================================================
            if model_name.startswith("rk_"):
                rk_stats = rk_model_stats[model_name]
                # Añadir el año a las variables estáticas
                X_rk = np.column_stack((X_rk_static, year_col))
                # Normalizar variables estáticas + año
                X_rk_norm = (X_rk - rk_stats["mean_X"]) / rk_stats["std_X"]
                # Añadir seno y coseno DESPUÉS de normalizar
                X_rk_norm_sin_cos = np.column_stack((X_rk_norm, month_sin_cos))
                # Normalizar coordenadas
                coords_norm = (coords_malla - rk_stats["mean_coords"]) / rk_stats["std_coords"]
                # Predicción
                prediction = model.predict(X_rk_norm_sin_cos, coords_norm, month_array).ravel()

            # ================================================
            # NEURAL NETWORK (NN y NN_FE)
            # ================================================
            else:
                # Seleccionar estadísticas según el tipo de NN
                if "fe" in model_name:
                    nn_stats = nn_fe_model_stats.get(model_name)
                else:
                    nn_stats = nn_model_stats.get(model_name)
                # Añadir el año a las variables estáticas
                X_nn = np.column_stack((X_nn_static, year_col))
                # Normalizar variables estáticas + año
                if nn_stats is not None:
                    X_nn_norm = (X_nn - nn_stats["mean"]) / nn_stats["std"]
                else:
                    X_nn_norm = X_nn
                # Añadir seno y coseno DESPUÉS de normalizar
                X_nn_norm_sin_cos = np.column_stack((X_nn_norm, month_sin_cos))
                # Predicción
                prediction = model.predict(X_nn_norm_sin_cos).ravel()

            # Guardar predicciones
            predictions[model_name].append(prediction)

        # -----------------------------------------------------
        # 6.5. GUARDAR INFORMACIÓN TEMPORAL Y ESPACIAL
        # -----------------------------------------------------

        years_results.append(np.full(n_stations, year))
        months_results.append(np.full(n_stations, month))

        station_ids_results.append(malla["station_id"].to_numpy())
        lat_results.append(coords_malla[:, 1])
        lon_results.append(coords_malla[:, 0])


    # =========================================================
    # 6.6. CONSTRUIR DATAFRAMES FINALES
    # =========================================================

    years_results = np.concatenate(years_results)
    months_results = np.concatenate(months_results)

    station_ids_results = np.concatenate(station_ids_results)
    lat_results = np.concatenate(lat_results)
    lon_results = np.concatenate(lon_results)

    for model_name in models:

        prediction_results = np.concatenate(predictions[model_name])

        result_df = pd.DataFrame({
            "station_id": station_ids_results,
            "lat": lat_results,
            "lon": lon_results,
            "year": years_results,
            "month": months_results,
            "prediction": prediction_results
        })

        all_results[model_name] = result_df



    # =========================================================
    # 7. SAVE INTERPOLATED MAPS
    # =========================================================

    for model_name, result in all_results.items():

        result.to_csv(
            f"src/results/interpolated_maps/{model_name}_interpolation.csv",
            index=False
        )

