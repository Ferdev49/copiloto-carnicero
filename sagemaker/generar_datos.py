"""
Genera 2 años de ventas diarias simuladas de una carnicería de barrio
(basadas en los patrones reales de una carnicería familiar en el Edo. de México):
  - fines de semana y quincenas se vende más
  - en diciembre y en festivos (12, 24 y 31 dic, 16 sep...) se dispara
Salida: datos/ventas_carniceria.csv
"""
import os
import numpy as np
import pandas as pd

# kg promedio por día (un martes normal)
PRODUCTOS = {
    "Bistec de res": 18,
    "Arrachera": 8,
    "Costilla de cerdo": 10,
    "Carne molida": 12,
    "Pechuga de pollo": 15,
    "Chorizo": 6,
}
# lunes=0 ... domingo=6
FACTOR_DIA = [0.8, 0.9, 0.95, 1.0, 1.2, 1.6, 1.4]
FESTIVOS = {(1, 1), (2, 5), (3, 21), (5, 1), (9, 15), (9, 16), (11, 2), (12, 12), (12, 24), (12, 31)}
PARA_ASAR = {"Arrachera", "Costilla de cerdo", "Chorizo"}


def es_quincena(d):
    return int(d.day in (1, 14, 15, 16, 29, 30, 31))


def generar(inicio="2024-12-01", fin="2026-11-30", semilla=7):
    rng = np.random.default_rng(semilla)
    filas = []
    for fecha in pd.date_range(inicio, fin):
        festivo = int((fecha.month, fecha.day) in FESTIVOS)
        for prod, base in PRODUCTOS.items():
            f = FACTOR_DIA[fecha.dayofweek]
            f *= 1.25 if es_quincena(fecha) else 1.0
            f *= 1.3 if fecha.month == 12 else 1.0
            if festivo:
                f *= 2.2 if prod in PARA_ASAR else 1.5
            kg = base * f * rng.normal(1.0, 0.08)
            filas.append({
                "fecha": fecha.date().isoformat(),
                "producto": prod,
                "dia_semana": fecha.dayofweek,
                "dia_mes": fecha.day,
                "mes": fecha.month,
                "es_quincena": es_quincena(fecha),
                "es_festivo": festivo,
                "kg_vendidos": round(max(kg, 0), 1),
            })
    return pd.DataFrame(filas)


if __name__ == "__main__":
    os.makedirs("datos", exist_ok=True)
    df = generar()
    df.to_csv("datos/ventas_carniceria.csv", index=False)
    print(f"{len(df)} filas -> datos/ventas_carniceria.csv")
