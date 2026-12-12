"""Reproduce el piloto simulado de consultas pediátricas de Villa Salobre."""

import argparse
import csv
import json
import math
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

RAIZ = Path(__file__).resolve().parent


def crear_serie(ruta: Path, dias: int, semilla: int) -> None:
    """Genera una serie ficticia con una señal introducida dos días antes."""
    azar = random.Random(semilla)
    particulas = []
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(["dia", "dia_semana", "pm25", "temperatura", "humedad", "consultas"])
        for dia in range(dias):
            invierno = math.cos(2 * math.pi * dia / 365)
            pm = max(1.0, 23 + 6 * invierno + azar.gauss(0, 5))
            particulas.append(pm)
            temperatura = 17 - 7 * invierno + azar.gauss(0, 2)
            humedad = 61 + 8 * invierno + azar.gauss(0, 5)
            laborable = dia % 7 < 5
            pm_previa = particulas[max(0, dia - 2)]
            media = math.exp(2.7 + 0.008 * pm_previa - 0.02 * temperatura + 0.25 * laborable)
            consultas = max(0, round(azar.gauss(media, math.sqrt(1.4 * media))))
            tabla.writerow([dia, dia % 7, pm, temperatura, humedad, consultas])


def convertir_efecto(beta: float, error: float, incremento: int) -> dict:
    """Expresa el RR, su intervalo de Wald aproximado y el cambio porcentual."""
    rr = math.exp(beta * incremento)
    inferior = math.exp((beta - 1.96 * error) * incremento)
    superior = math.exp((beta + 1.96 * error) * incremento)
    return {
        "rr": round(rr, 4),
        "ic95": [round(inferior, 4), round(superior, 4)],
        "cambio_porcentual": round(100 * (rr - 1), 2),
    }


def ejecutar(rscript: str) -> dict:
    config = json.loads((RAIZ / "ajustes.json").read_text(encoding="utf-8"))
    with TemporaryDirectory() as carpeta:
        serie = Path(carpeta) / "serie.csv"
        coeficientes = Path(carpeta) / "coeficientes.csv"
        crear_serie(serie, config["dias_simulados"], config["semilla"])
        subprocess.run(
            [
                rscript, str(RAIZ / "ajuste.R"), str(serie),
                ",".join(map(str, config["rezagos_dias"])),
                str(config["grados_libertad_tiempo"]), str(coeficientes),
            ],
            check=True,
        )
        with coeficientes.open(encoding="utf-8", newline="") as archivo:
            estimaciones = [
                {
                    "rezago_dias": int(fila["rezago"]),
                    "dias_analizados": int(fila["dias_analizados"]),
                    **convertir_efecto(
                        float(fila["beta"]), float(fila["error_estandar"]),
                        config["incremento_ug_m3"],
                    ),
                }
                for fila in csv.DictReader(archivo)
            ]
    return {
        "origen": "simulacion_villa_salobre",
        "semilla": config["semilla"],
        "incremento_ug_m3": config["incremento_ug_m3"],
        "estimaciones": estimaciones,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript", help="Ruta a Rscript si no está en PATH.")
    parser.add_argument("--salida", type=Path, help="Archivo JSON de salida.")
    args = parser.parse_args()
    resultado = json.dumps(ejecutar(args.rscript), ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(resultado + "\n", encoding="utf-8")
    else:
        print(resultado)


if __name__ == "__main__":
    main()
