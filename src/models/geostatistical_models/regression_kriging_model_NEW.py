from math import dist
from scipy.spatial.distance import pdist

import numpy as np
import pandas as pd

from models.base_spatial_model import BaseSpatialModel
from sklearn.linear_model import LinearRegression
from pykrige.ok import OrdinaryKriging

from models.geostatistical_models.variogram_analysis import VariogramAnalysis


class RegressionKrigingModel(BaseSpatialModel):

    def __init__(
        self,
        regression_model=None
    ):
        if regression_model is None:
            regression_model = LinearRegression()

        self.regression_model = regression_model

        # Claves: meses del 1 al 12; valores: modelo y parámetros del variograma.
        self.variograms = {month: None for month in range(1, 13)}
        self.kriging_models = {}

    @staticmethod
    def _validate_months(months, n_samples):
        if months is None:
            raise ValueError("Debes proporcionar el mes de cada muestra.")

        months = np.asarray(months)
        if months.ndim != 1 or len(months) != n_samples:
            raise ValueError("Debe haber un mes por cada muestra.")
        if not np.issubdtype(months.dtype, np.number):
            raise ValueError("Los meses deben ser valores numéricos del 1 al 12.")
        if (
            not np.isfinite(months).all()
            or np.any(months != np.floor(months))
            or np.any((months < 1) | (months > 12))
        ):
            raise ValueError("Los meses deben ser enteros del 1 al 12.")

        return months.astype(int)

    @staticmethod
    def _validate_station_ids(station_ids, n_samples):
        if station_ids is None:
            raise ValueError("Debes proporcionar el identificador de cada estación.")

        station_ids = np.asarray(station_ids)
        if station_ids.ndim != 1 or len(station_ids) != n_samples:
            raise ValueError("Debe haber un identificador de estación por muestra.")
        if pd.isna(station_ids).any():
            raise ValueError("Los identificadores de estación no pueden estar vacíos.")

        return station_ids

    @staticmethod
    def _aggregate_station_month_residuals(coords, residuals, months, station_ids):
        samples = pd.DataFrame({
            "station_id": station_ids,
            "month": months,
            "lon": coords[:, 0],
            "lat": coords[:, 1],
            "residuals": residuals
        })
        return samples.groupby(
            ["station_id", "month"],
            as_index=False,
            sort=False
        ).agg({
            "lon": "mean",
            "lat": "mean",
            "residuals": "mean"
        })

    def _get_variogram(self, month):
        if month not in self.variograms or self.variograms[month] is None:
            raise ValueError(f"No hay un variograma ajustado para el mes {month}.")
        return self.variograms[month]

    def get_variogram_model(self, month):
        return self._get_variogram(month)["model"]

    def get_variogram_params(self, month):
        return self._get_variogram(month)["params"]

    def fit(self, X, y, coords, months=None, station_ids=None):
        X = np.asarray(X)
        y = np.asarray(y)
        coords = np.asarray(coords)
        months = self._validate_months(months, len(y))
        station_ids = self._validate_station_ids(station_ids, len(y))

        if X.ndim != 2 or X.shape[0] != len(y) or coords.shape != (len(y), 2):
            raise ValueError("X, y y coords deben tener el mismo número de muestras.")

        valid = (
            np.isfinite(X).all(axis=1)
            & np.isfinite(y)
            & np.isfinite(coords).all(axis=1)
        )
        X = X[valid]
        y = y[valid]
        coords = coords[valid]
        months = months[valid]
        station_ids = station_ids[valid]
        if len(y) == 0:
            raise ValueError("No hay muestras válidas para entrenar el modelo.")

        self.regression_model.fit(X, y)
        residuals = y - self.regression_model.predict(X)
        monthly_residuals = self._aggregate_station_month_residuals(
            coords,
            residuals,
            months,
            station_ids
        )

        fitted_variograms = {month: None for month in range(1, 13)}
        fitted_kriging_models = {}
        for month in np.unique(monthly_residuals["month"]):
            month_samples = monthly_residuals[
                monthly_residuals["month"] == month
            ]
            if len(month_samples) < 3:
                raise ValueError(
                    f"Se necesitan al menos 3 estaciones para ajustar "
                    f"el variograma del mes {month}."
                )

            variogram_analysis = VariogramAnalysis(
                month_samples,
                x_col="lon",
                y_col="lat",
                value_col="residuals"
            )
            variogram_analysis.compute_experimental_variogram()
            _, best_variogram = variogram_analysis.compare_models(plot=False)

            fitted_variograms[int(month)] = {
                "model": best_variogram["model"],
                "params": {
                    "sill": best_variogram["sill"],
                    "range": best_variogram["range"],
                    "nugget": best_variogram["nugget"]
                }
            }
            # print(
            #     f"Mes {month}: variograma seleccionado "
            #     f"{fitted_variograms[int(month)]['model']}"
            # )

            fitted_kriging_models[int(month)] = OrdinaryKriging(
                month_samples["lon"].to_numpy(),
                month_samples["lat"].to_numpy(),
                month_samples["residuals"].to_numpy(),
                variogram_model=best_variogram["model"],
                variogram_parameters=fitted_variograms[int(month)]["params"],
                verbose=False,
                enable_plotting=False
            )

        self.variograms = fitted_variograms
        self.kriging_models = fitted_kriging_models

    def predict(self, X_new, coords_new, months=None, type="points"):
        if not self.kriging_models:
            raise ValueError("El modelo no está entrenado.")

        X_new = np.asarray(X_new)
        coords_new = np.asarray(coords_new)
        if X_new.ndim != 2 or coords_new.ndim != 2 or coords_new.shape[1] != 2:
            raise ValueError("X_new y coords_new deben ser matrices compatibles.")
        if len(X_new) != len(coords_new):
            raise ValueError("X_new y coords_new deben tener el mismo número de filas.")

        if np.isscalar(months):
            month_values = self._validate_months([months], 1)
            months = np.full(len(X_new), month_values[0], dtype=int)
        else:
            months = self._validate_months(months, len(X_new))

        reg_pred = np.asarray(self.regression_model.predict(X_new)).ravel()
        if type == "grid":
            unique_months = np.unique(months)
            if len(unique_months) != 1:
                raise ValueError("Las predicciones de tipo grid requieren un único mes.")
            month = int(unique_months[0])
            if month not in self.kriging_models:
                raise ValueError(f"No hay un modelo de kriging para el mes {month}.")
            krig_res, _ = self.kriging_models[month].execute(
                type,
                coords_new[:, 0],
                coords_new[:, 1]
            )
            krig_res = np.asarray(krig_res).ravel()
        elif type == "points":
            krig_res = np.empty(len(X_new), dtype=float)
            for month in np.unique(months):
                if month not in self.kriging_models:
                    raise ValueError(f"No hay un modelo de kriging para el mes {month}.")
                month_mask = months == month
                month_residuals, _ = self.kriging_models[int(month)].execute(
                    type,
                    coords_new[month_mask, 0],
                    coords_new[month_mask, 1]
                )
                krig_res[month_mask] = np.asarray(month_residuals).ravel()
        else:
            raise ValueError("type debe ser 'points' o 'grid'.")

        if reg_pred.shape != krig_res.shape:
            raise ValueError("Las predicciones de regresión y kriging no coinciden.")

        return reg_pred + krig_res