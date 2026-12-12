from pathlib import Path
from itertools import combinations

import pandas as pd

from evaluation.comparison_metrics import (
    prepare_pair,
    calculate_pixel_metrics,
    summarize_pixel_metrics,
    calculate_temporal_metrics,
    calculate_spatial_metrics
)
from evaluation.data_utils import load_predictions


# ============================================================
# CONFIGURACIÓN
# ============================================================

MODELS = ["rk", "nn", "nn_fe"]
VARIABLES = ["tg", "tn", "tx", "rr"]

PREDICTIONS_DIR = Path(
    "src/results/interpolation"
)

OUTPUT_DIR = Path(
    "src/results/evaluation/model_comparison"
)


# ============================================================
# ORQUESTADOR
# ============================================================

def run_model_comparison(
    variables=VARIABLES,
    models=MODELS,
    predictions_dir=PREDICTIONS_DIR,
    output_dir=OUTPUT_DIR
):
    """
    Ejecuta la comparación entre todos los pares de modelos
    para las variables indicadas.

    Guarda resultados por variable y pareja de modelos.
    """

    predictions_dir = Path(predictions_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for variable in variables:

        print(f"\nComparando variable: {variable}")

        variable_dir = output_dir / variable
        variable_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Cargar los modelos una sola vez por variable
        predictions = {
            model: load_predictions(
                model=model,
                variable=variable,
                predictions_dir=predictions_dir
            )
            for model in models
        }

        # Comparaciones por parejas
        for model_a, model_b in combinations(models, 2):

            print(f"  {model_a} vs {model_b}")

            pair_dir = (
                variable_dir / f"{model_a}_vs_{model_b}"
            )

            pair_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Alinear píxeles y fechas comunes
            merged = prepare_pair(
                predictions[model_a],
                predictions[model_b]
            )

            if merged.empty:
                print(
                    "    No hay observaciones comunes."
                )
                continue

            # ------------------------------------------------
            # 1. MÉTRICAS POR PÍXEL
            # ------------------------------------------------

            pixel_metrics = calculate_pixel_metrics(
                merged,
                model_a_name=model_a,
                model_b_name=model_b
            )

            pixel_metrics.to_csv(
                pair_dir / "pixel_metrics.csv",
                index=False
            )

            pixel_summary = summarize_pixel_metrics(
                pixel_metrics
            )

            pixel_summary.to_csv(
                pair_dir / "pixel_summary.csv",
                index=False
            )

            # ------------------------------------------------
            # 2. MÉTRICAS TEMPORALES
            # ------------------------------------------------

            (
                temporal_summary,
                temporal_series,
                annual_cycle
            ) = calculate_temporal_metrics(
                merged,
                model_a_name=model_a,
                model_b_name=model_b
            )

            temporal_summary.to_csv(
                pair_dir / "temporal_summary.csv",
                index=False
            )

            temporal_series.to_csv(
                pair_dir / "temporal_series.csv",
                index=False
            )

            annual_cycle.to_csv(
                pair_dir / "annual_cycle.csv",
                index=False
            )

            # ------------------------------------------------
            # 3. MÉTRICAS ESPACIALES
            # ------------------------------------------------

            spatial_summary, spatial_map = (
                calculate_spatial_metrics(
                    merged,
                    model_a_name=model_a,
                    model_b_name=model_b
                )
            )

            spatial_summary.to_csv(
                pair_dir / "spatial_summary.csv",
                index=False
            )

            spatial_map.to_csv(
                pair_dir / "spatial_map.csv",
                index=False
            )

            print(
                f"    Comparación completada: "
                f"{len(merged)} observaciones comunes."
            )

    print("\nComparación de modelos finalizada.")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    run_model_comparison()