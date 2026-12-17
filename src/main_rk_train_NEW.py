import json
from flask import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler

from data_reader.spatial_data_loader_NEW import SpatialDataLoader
from models.geostatistical_models.regression_kriging_model_NEW import RegressionKrigingModel
from data_reader.spatial_preprocessor_NEW import SpatialPreprocessor
# from models.nn_models.cnn_model_old import run_model
from utils.tools_NEW import compare_stations, cross_validate_group_kfold, save_model

# -------------------------
# CONFIGURACIÓN
# -------------------------
# varNames = ["rr", "tg", "tn", "tx"]
# varFilter = [
#     "Longitud","Latitud","topo","topo2","topo3","DistCosta",
#     "DistCosta2","DistCosta3","N","NW","W","SW","S","SE","E","NE",
#     "distN","distNW","distW","distSW","distS","distSE","distE","distNE",
#     "aspect","slope","vcurv", "hcurv","curv"]

# ---------------------------
# MODELO DE KRIGING REGRESIVO
# ---------------------------
def train_regression_kriging_case(loader, preprocessor, covars, filepath, case_name=None):

    # Cargamos datos y construimos dataset con covariables
    raw = loader.load_climate_variable(filepath=filepath)
    # Calculamos promedio de la var climatica por estación y eliminamos estaciones con promedio NaN
    # avg = loader.mean_per_station(raw)
    notna = loader.remove_nan_values(raw)
    # print('Estaciones con datos faltantes:') 76
    # print(avg[avg['value'].isna()])
    compare_stations(notna, covars)

    if case_name:
        print(f"\n### CASO: {case_name} ###")

    # AÑADIR COLUMNAS MES_SEN, MES_COS
    notna_with_months = loader.add_monthly_sin_cos(notna)

    # Unimos con covariables topográficas
    data = loader.join_covars(notna_with_months, covars)
    # precip.to_csv(os.path.join('data', 'precip_filled.csv'), index=False) >>>>>>>>>>>> TODO: HAY ESTACIONES QUE NO APARECEN 
    #                                                                                          EN EL DATASET DE COVARIABLES, REVISAR

    # Preparamos datos para el modelo
    X, y, coords, station_ids, month_features = preprocessor.get_model_arrays(data)
    months = month_features[:, 0].astype(int)

    scaler = StandardScaler()
    # Normalizamos covariables
    X_norm = scaler.fit_transform(X)
    mean_X = scaler.mean_.copy()
    std_X = scaler.scale_.copy()
    # Añadimos mes_sin y mes_cos a las covariables normalizadas
    X_norm = np.column_stack((X_norm, month_features[:, 1:3]))
    # Normalizamos coordenadas
    coords_norm = scaler.fit_transform(coords)
    mean_coords = scaler.mean_.copy()
    std_coords = scaler.scale_.copy()

    # Ajustamos modelo de regresión-kriging
    model = RegressionKrigingModel()
    model.fit(X_norm, y, coords_norm, months, station_ids)

    scores = cross_validate_group_kfold(
        X,
        y,
        coords,
        months,
        station_ids,
        months_sen_cos=month_features[:, 1:3]
    )
    # model.fit(X_norm, y, coords_norm, months, station_ids)

    return model, scores, mean_X, std_X, mean_coords, std_coords


# ---------------------------
# PROGRAMA PRINCIPAL
# ---------------------------
if __name__ == "__main__":
    
    loader = SpatialDataLoader(
        master_path="data/Master.txt",
        covariates_path="data/coVariables.csv"
    )
    preprocessor = SpatialPreprocessor()
    saved_models_dir = "src/models/geostatistical_models/saved_models_NEW"

    # ---------------------------
    # CARGAR COVARIABLES
    # ---------------------------
    covars = loader.covariate() 
    covars = loader.delete_duplicates_in_covariates() # Elimina estaciones duplicadas dentro del fichero de covariables
    # Ver filas con al menos un NaN
    # rows_with_nan = covars[covars.isna().any(axis=1)]
    # print("Filas con al menos un NaN:")
    # print(rows_with_nan)
    
    # COLUMNAS DE COVAR ANTES DE LOS ENTRENOS
    # Index(['station_id', 'Longitud', 'Latitud', 'topo', 'topo2', 'topo3',
    #        'DistCosta', 'DistCosta2', 'DistCosta3', 'N', 'NW', 'W', 'SW', 'S',
    #        'SE', 'E', 'NE', 'distN', 'distNW', 'distW', 'distSW', 'distS',
    #        'distSE', 'distE', 'distNE', 'aspect', 'slope', 'vcurv', 'hcurv',
    #        'curv', 'swi'],
    #       dtype='object')


    # ---------------------------
    # CASO: PRECIPITACIÓN
    # ---------------------------
    rk_precip, scores_precip, mean_X_precip, std_X_precip, mean_coords_precip, std_coords_precip = train_regression_kriging_case(
        loader,
        preprocessor,
        covars,
        "data/training/ECA_blend_rr.csv",
        case_name="PRECIPITACIÓN"
    )
    save_model(rk_precip, saved_models_dir, "rk_rr")


    # ---------------------------
    # CASO: TEMPERATURA MEDIA
    # ---------------------------
    rk_tg, scores_tg, mean_X_tg, std_X_tg, mean_coords_tg, std_coords_tg = train_regression_kriging_case(
        loader,
        preprocessor,
        covars,
        "data/training/ECA_blend_tg.csv",
        case_name="TEMPERATURA MEDIA"
    )
    save_model(rk_tg, saved_models_dir, "rk_tg")


    # ---------------------------
    # CASO: TEMPERATURA MÁXIMA
    # ---------------------------
    rk_tx, scores_tx, mean_X_tx, std_X_tx, mean_coords_tx, std_coords_tx = train_regression_kriging_case(
        loader,
        preprocessor,
        covars,
        "data/training/ECA_blend_tx.csv",
        case_name="TEMPERATURA MAXIMA"
    )
    save_model(rk_tx, saved_models_dir, "rk_tx")


    # ---------------------------
    # CASO: TEMPERATURA MÍNIMA
    # ---------------------------
    rk_tn, scores_tn, mean_X_tn, std_X_tn, mean_coords_tn, std_coords_tn = train_regression_kriging_case(
        loader,
        preprocessor,
        covars,
        "data/training/ECA_blend_tn.csv",
        case_name="TEMPERATURA MINIMA"
    )
    save_model(rk_tn, saved_models_dir, "rk_tn")


    # ----------------------------------------------------
    # GUARDAR ESTADÍSTICAS DE NORMALIZACIÓN DE CADA MODELO
    # ----------------------------------------------------        
    os.makedirs(saved_models_dir, exist_ok=True)
    model_stats = {
        "rk_rr": {"mean_X": mean_X_precip.tolist(), "std_X": std_X_precip.tolist(), "mean_coords": mean_coords_precip.tolist(), "std_coords": std_coords_precip.tolist()},
        "rk_tg": {"mean_X": mean_X_tg.tolist(), "std_X": std_X_tg.tolist(), "mean_coords": mean_coords_tg.tolist(), "std_coords": std_coords_tg.tolist()},
        "rk_tn": {"mean_X": mean_X_tn.tolist(), "std_X": std_X_tn.tolist(), "mean_coords": mean_coords_tn.tolist(), "std_coords": std_coords_tn.tolist()},
        "rk_tx": {"mean_X": mean_X_tx.tolist(), "std_X": std_X_tx.tolist(), "mean_coords": mean_coords_tx.tolist(), "std_coords": std_coords_tx.tolist()},
    }

    json_path = os.path.join(saved_models_dir, "model_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(model_stats, f, ensure_ascii=False, indent=4)