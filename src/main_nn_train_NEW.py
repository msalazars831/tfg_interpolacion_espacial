import json
import os
import numpy as np

from data_reader.spatial_data_loader_NEW import SpatialDataLoader
# from data_reader.spatial_preprocessor_NEW import SpatialPreprocessor
from models.nn_models.nn_model_NEW import run_model, cross_validate_model, run_model_fixed_epochs
from utils.tools_NEW import save_model


if __name__ == "__main__":
    
    varNames = ["rr", "tg", "tn", "tx"]
    varFilters = [
        "Longitud","Latitud","topo","topo2","topo3","DistCosta",
        "DistCosta2","DistCosta3","N","NW","W","SW","S","SE","E","NE",
        "distN","distNW","distW","distSW","distS","distSE","distE","distNE",
        "aspect","slope","vcurv", "hcurv","curv"]
    
    loader = SpatialDataLoader(
        master_path="data/Master.txt",
        covariates_path="data/coVariables.csv"
    )
    # preprocessor = SpatialPreprocessor()
    # ---------------------------------------------
    # DEFINIR DIRECTORIO PARA GUARDAR MODELOS
    # ---------------------------------------------
    saved_models_dir = "src/models/nn_models/saved_models_NEW"
    # fixed epochs version
    saved_models_dir_fe = "src/models/nn_models/saved_models_NEW_fe"
    # ---------------------------
    # CARGAR COVARIABLES
    # ---------------------------
    covars = loader.covariate() 
    covars = loader.delete_duplicates_in_covariates()


    # ---------------------------------------------
    # CARGAR VARIABLE CLIMÁTICA *PRECIPITACIÓN*
    # ---------------------------------------------
    raw_precip = loader.load_climate_variable(filepath="data/training/ECA_blend_rr.csv")
    # Eliminamos estaciones con promedio NaN
    notna_precip = loader.remove_nan_values(raw_precip)
    # Añadir columnas month_sin, month_cos
    notna_precip_with_sen_cos = loader.add_monthly_sin_cos(notna_precip)
    notna_precip_with_sen_cos = notna_precip_with_sen_cos.drop(columns=['month'])

    nn_precip, mean_precip, std_precip = run_model(
            obs_coVar=covars,
            obs=notna_precip_with_sen_cos,
            varFilter=varFilters
        )
    scores_precip = cross_validate_model(obs_coVar=covars, obs=notna_precip_with_sen_cos, varFilter=varFilters)
    epochs_precip = int(np.median(scores_precip["epochs"]))
    # Enfoque con epochs fijas y tomando todas las observaciones para entrenar el modelo, sin validación interna del modelo
    nn_precip_fe, mean_precip_fe, std_precip_fe = run_model_fixed_epochs(
        obs_coVar=covars,
        obs=notna_precip_with_sen_cos,
        varFilter=varFilters,
        epochs=epochs_precip
    )
    save_model(nn_precip, saved_models_dir, "nn_rr")
    save_model(nn_precip_fe, saved_models_dir_fe, "nn_rr_fe")
    

    # ---------------------------------------------
    # CARGAR VARIABLE CLIMÁTICA *TEMPERATURA MEDIA*
    # ---------------------------------------------
    raw_tg = loader.load_climate_variable(filepath="data/training/ECA_blend_tg.csv")
    # Eliminamos estaciones con promedio NaN
    notna_tg = loader.remove_nan_values(raw_tg)
    # Añadir columnas month_sin, month_cos
    notna_tg_with_sen_cos = loader.add_monthly_sin_cos(notna_tg)
    notna_tg_with_sen_cos = notna_tg_with_sen_cos.drop(columns=['month'])
    
    nn_tg, mean_tg, std_tg = run_model(
                obs_coVar=covars,
                obs=notna_tg_with_sen_cos,
                varFilter=varFilters
            )
    scores_tg = cross_validate_model(obs_coVar=covars, obs=notna_tg_with_sen_cos, varFilter=varFilters)
    epochs_tg = int(np.median(scores_tg["epochs"]))
    # Enfoque con epochs fijas y tomando todas las observaciones para entrenar el modelo, sin validación interna del modelo
    nn_tg_fe, mean_tg_fe, std_tg_fe = run_model_fixed_epochs(
        obs_coVar=covars,
        obs=notna_tg_with_sen_cos,
        varFilter=varFilters,
        epochs=epochs_tg
    )
    save_model(nn_tg, saved_models_dir, "nn_tg")
    save_model(nn_tg_fe, saved_models_dir_fe, "nn_tg_fe")
    

    # ----------------------------------------------
    # CARGAR VARIABLE CLIMÁTICA *TEMPERATURA MINIMA*
    # ----------------------------------------------
    raw_tn = loader.load_climate_variable(filepath="data/training/ECA_blend_tn.csv")
    # Eliminamos estaciones con promedio NaN
    notna_tn = loader.remove_nan_values(raw_tn)
    # Añadir columnas month_sin, month_cos
    notna_tn_with_sen_cos = loader.add_monthly_sin_cos(notna_tn)
    notna_tn_with_sen_cos = notna_tn_with_sen_cos.drop(columns=['month'])
    
    nn_tn, mean_tn, std_tn = run_model(
            obs_coVar=covars,
            obs=notna_tn_with_sen_cos,
            varFilter=varFilters
        )
    scores_tn = cross_validate_model(obs_coVar=covars, obs=notna_tn_with_sen_cos, varFilter=varFilters)
    epochs_tn = int(np.median(scores_tn["epochs"]))
    # Enfoque con epochs fijas y tomando todas las observaciones para entrenar el modelo, sin validación interna del modelo
    nn_tn_fe, mean_tn_fe, std_tn_fe = run_model_fixed_epochs(
        obs_coVar=covars,
        obs=notna_tn_with_sen_cos,
        varFilter=varFilters,
        epochs=epochs_tn
    )
    save_model(nn_tn, saved_models_dir, "nn_tn")
    save_model(nn_tn_fe, saved_models_dir_fe, "nn_tn_fe")
    

    # ----------------------------------------------
    # CARGAR VARIABLE CLIMÁTICA *TEMPERATURA MAXIMA*
    # ----------------------------------------------
    raw_tx = loader.load_climate_variable(filepath="data/training/ECA_blend_tx.csv")
    # Eliminamos estaciones con promedio NaN
    notna_tx = loader.remove_nan_values(raw_tx)
    # Añadir columnas month_sin, month_cos
    notna_tx_with_sen_cos = loader.add_monthly_sin_cos(notna_tx)
    notna_tx_with_sen_cos = notna_tx_with_sen_cos.drop(columns=['month'])

    nn_tx, mean_tx, std_tx = run_model(
            obs_coVar=covars,
            obs=notna_tx_with_sen_cos,
            varFilter=varFilters
        )
    scores_tx = cross_validate_model(obs_coVar=covars, obs=notna_tx_with_sen_cos, varFilter=varFilters)
    epochs_tx = int(np.median(scores_tx["epochs"]))
    # Enfoque con epochs fijas y tomando todas las observaciones para entrenar el modelo, sin validación interna del modelo
    nn_tx_fe, mean_tx_fe, std_tx_fe = run_model_fixed_epochs(
        obs_coVar=covars,
        obs=notna_tx_with_sen_cos,
        varFilter=varFilters,
        epochs=epochs_tx
    )
    save_model(nn_tx, saved_models_dir, "nn_tx")
    save_model(nn_tx_fe, saved_models_dir_fe, "nn_tx_fe")


    # ----------------------------------------------------
    # GUARDAR ESTADÍSTICAS DE NORMALIZACIÓN DE CADA MODELO
    # ----------------------------------------------------        
    os.makedirs(saved_models_dir, exist_ok=True)
    model_stats = {
        "nn_rr": {"mean": mean_precip.tolist(), "std": std_precip.tolist()},
        "nn_tg": {"mean": mean_tg.tolist(), "std": std_tg.tolist()},
        "nn_tn": {"mean": mean_tn.tolist(), "std": std_tn.tolist()},
        "nn_tx": {"mean": mean_tx.tolist(), "std": std_tx.tolist()},
    }

    json_path = os.path.join(saved_models_dir, "model_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(model_stats, f, ensure_ascii=False, indent=4)

    # Enfoque con épocas fijas
    os.makedirs(saved_models_dir_fe, exist_ok=True)
    model_stats = {
        "nn_rr_fe": {"mean": mean_precip_fe.tolist(), "std": std_precip_fe.tolist()},
        "nn_tg_fe": {"mean": mean_tg_fe.tolist(), "std": std_tg_fe.tolist()},
        "nn_tn_fe": {"mean": mean_tn_fe.tolist(), "std": std_tn_fe.tolist()},
        "nn_tx_fe": {"mean": mean_tx_fe.tolist(), "std": std_tx_fe.tolist()},
    }
    
    json_path = os.path.join(saved_models_dir_fe, "model_stats.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(model_stats, f, ensure_ascii=False, indent=4)


    # ------------------------------
    # GUARDAR SCORES DE CADA MODELO
    # ------------------------------
    cv_scores = {
        "nn_rr": {metric: values.tolist() for metric, values in scores_precip.items()},
        "nn_tg": {metric: values.tolist() for metric, values in scores_tg.items()},
        "nn_tn": {metric: values.tolist() for metric, values in scores_tn.items()},
        "nn_tx": {metric: values.tolist() for metric, values in scores_tx.items()},
    }

    cv_scores_path = os.path.join(saved_models_dir, "cv_scores.json")
    with open(cv_scores_path, "w", encoding="utf-8") as f:
        json.dump(cv_scores, f, ensure_ascii=False, indent=4)