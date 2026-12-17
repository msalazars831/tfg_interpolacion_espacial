from pathlib import Path

from data_reader.spatial_data_loader_NEW import SpatialDataLoader
from evaluation.data_utils import load_predictions, load_real_observations, match_observations_predictions
from evaluation.real_metrics import calculate_all_evaluation_metrics


# ============================================================
# CONFIGURACIÓN
# ============================================================

MODELS = ["rk", "nn", "nn_fe"]
VARIABLES = ["tg", "tn", "tx", "rr"]

PREDICTIONS_DIR = Path(
    "src/results/interpolation"
)

OUTPUT_DIR = Path(
    "src/results/evaluation/real_evaluation"
)

MAX_DISTANCE_KM = 15


# ============================================================
# ORQUESTADOR
# ============================================================

def run_real_evaluation(
    loader,
    climate_filepaths,
    variables=VARIABLES,
    models=MODELS,
    predictions_dir=PREDICTIONS_DIR,
    output_dir=OUTPUT_DIR,
    max_distance_km=MAX_DISTANCE_KM
):
    """
    Evalúa las predicciones de cada modelo frente a las
    observaciones reales.

    Parámetros
    ----------
    loader:
        Instancia de SpatialDataLoader.

    climate_filepaths:
        Diccionario con la ruta del fichero climático de cada
        variable.

    max_distance_km:
        Distancia máxima permitida entre una estación y el
        píxel de predicción más cercano.
    """

    predictions_dir = Path(predictions_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for variable in variables:

        print(f"\nEvaluando variable: {variable}")

        if variable not in climate_filepaths:
            raise KeyError(
                f"No se ha proporcionado el fichero real "
                f"de la variable {variable}."
            )

        variable_dir = output_dir / variable

        variable_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ----------------------------------------------------
        # Cargar observaciones reales una vez por variable
        # ----------------------------------------------------

        observations = load_real_observations(
            loader=loader,
            filepath=climate_filepaths[variable]
        )
        # Esta funcion hace tambien la union con covariables para conseguir lon y lat

        print(
            f"  Observaciones reales cargadas: "
            f"{len(observations)}"
        )

        # ----------------------------------------------------
        # Evaluar cada modelo
        # ----------------------------------------------------

        for model in models:

            print(f"  Evaluando modelo: {model}")

            model_dir = variable_dir / model

            model_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Cargar predicciones
            predictions = load_predictions(
                model=model,
                variable=variable,
                predictions_dir=predictions_dir
            )

            # Emparejar estaciones, píxeles y fechas
            matched = match_observations_predictions(
                observations=observations,
                predictions=predictions,
                max_distance_km=max_distance_km
            )

            if matched.empty:
                print(
                    "    No se han encontrado observaciones "
                    "emparejadas con las predicciones."
                )
                continue

            # Guardar datos emparejados
            matched.to_csv(
                model_dir / "matched_observations.csv",
                index=False
            )

            # Calcular métricas
            metrics = calculate_all_evaluation_metrics(
                matched
            )

            # Guardar cada conjunto de métricas
            for metric_name, metric_data in metrics.items():

                metric_data.to_csv(
                    model_dir / f"{metric_name}_metrics.csv",
                    index=False
                )

            print(
                f"    Evaluación completada: "
                f"{len(matched)} observaciones emparejadas."
            )

    print("\nEvaluación frente a datos reales finalizada.")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    loader = SpatialDataLoader(
        master_path="data/Master.txt",
        covariates_path="data/coVariables.csv"
    )

    climate_filepaths = {
        "tg": "data/eval/ECA_blend_tg.csv",
        "tn": "data/eval/ECA_blend_tn.csv",
        "tx": "data/eval/ECA_blend_tx.csv",
        "rr": "data/eval/ECA_blend_rr.csv"
    }

    run_real_evaluation(
        loader=loader,
        climate_filepaths=climate_filepaths
    )