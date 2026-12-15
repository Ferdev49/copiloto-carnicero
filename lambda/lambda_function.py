"""
Lambda del Copiloto Carnicero.
1) Arma las variables de la fecha pedida para cada producto.
2) Pide la predicción al endpoint de SageMaker (kg por producto).
3) Le pasa los números a Bedrock para convertirlos en una recomendación clara.
"""
import json
import math
import os
from datetime import date, timedelta, datetime, timezone

import boto3

ENDPOINT = os.environ["SAGEMAKER_ENDPOINT"]
MODEL_ID = os.environ["BEDROCK_MODEL_ID"]

sm = boto3.client("sagemaker-runtime")
bedrock = boto3.client("bedrock-runtime")

# kg de un día normal (base del modelo, para comparar)
PRODUCTOS = {
    "Bistec de res": 18, "Arrachera": 8, "Costilla de cerdo": 10,
    "Carne molida": 12, "Pechuga de pollo": 15, "Chorizo": 6,
}
FESTIVOS = {(1, 1), (2, 5), (3, 21), (5, 1), (9, 15), (9, 16), (11, 2), (12, 12), (12, 24), (12, 31)}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "content-type",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
}


def responder(status, cuerpo):
    return {"statusCode": status, "headers": {**CORS, "Content-Type": "application/json"},
            "body": json.dumps(cuerpo, ensure_ascii=False)}


def variables(d):
    return {
        "dia_semana": d.weekday(), "dia_mes": d.day, "mes": d.month,
        "es_quincena": int(d.day in (1, 14, 15, 16, 29, 30, 31)),
        "es_festivo": int((d.month, d.day) in FESTIVOS),
    }


def predecir(d):
    v = variables(d)
    instancias = [{"producto": p, **v} for p in PRODUCTOS]
    r = sm.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                           Accept="application/json",
                           Body=json.dumps({"instancias": instancias}))
    kg = json.loads(r["Body"].read())["predicciones"]
    # La meta se calcula aquí (no en el LLM): predicción + 10% de margen, redondeada hacia arriba
    return v, [{"producto": p, "kg_estimados": k, "kg_dia_normal": PRODUCTOS[p],
                "kg_meta": math.ceil(k * 1.10)}
               for p, k in zip(PRODUCTOS, kg)]


def recomendar(d, v, tabla):
    contexto = (
        f"Fecha: {DIAS[d.weekday()]} {d.isoformat()}. "
        f"Quincena: {'sí' if v['es_quincena'] else 'no'}. Festivo: {'sí' if v['es_festivo'] else 'no'}.\n"
        + "\n".join(f"- {t['producto']}: se estiman {t['kg_estimados']} kg (día normal: {t['kg_dia_normal']} kg). "
                    f"META: {t['kg_meta']} kg" for t in tabla)
    )
    instrucciones = (
        "Eres el copiloto de una distribuidora de carne familiar en México que compra y procesa "
        "su propia carne. Un modelo predijo cuántos kg se venderán de cada producto. Convierte esos "
        "números en la meta de producción del día para el dueño, que no sabe de tecnología. "
        "Responde en español sencillo, máximo 120 palabras:\n"
        "1) Una frase de cómo viene el día (tranquilo, normal o fuerte) comparado con un día normal, y por qué.\n"
        "2) 'Meta de producción:' y la lista de cada producto con su META en kg, copiada tal cual (ya incluye 10% de margen). No hagas cuentas.\n"
        "3) Un consejo práctico acorde al día: si es fuerte, reforzar personal y procesar desde el día anterior; "
        "si es tranquilo, no preparar de más y aprovechar para tareas pendientes.\n"
        "No inventes productos ni cifras distintas a las que te doy."
    )
    r = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": instrucciones}],
        messages=[{"role": "user", "content": [{"text": contexto}]}],
        inferenceConfig={"maxTokens": 400, "temperature": 0.3},
    )
    return r["output"]["message"]["content"][0]["text"]


def lambda_handler(event, context):
    metodo = event.get("requestContext", {}).get("http", {}).get("method", "POST")
    if metodo == "OPTIONS":
        return responder(200, {})
    try:
        body = json.loads(event.get("body") or "{}")
        hoy_mx = (datetime.now(timezone.utc) - timedelta(hours=6)).date()
        d = date.fromisoformat(body["fecha"]) if body.get("fecha") else hoy_mx + timedelta(days=1)
        v, tabla = predecir(d)
        return responder(200, {"fecha": d.isoformat(), "dia": DIAS[d.weekday()],
                               "predicciones": tabla, "recomendacion": recomendar(d, v, tabla)})
    except Exception as e:
        print("ERROR:", repr(e))
        return responder(500, {"error": str(e)})
