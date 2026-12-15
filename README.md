# 🥩 Copiloto Carnicero

**Hackathon AWS · Reto 1: Copilotos inteligentes**
Autor: Fernando Becerril Padilla ([@Ferdev49](https://github.com/Ferdev49))

**Demo en línea:** http://copiloto-carnicero-web-153079315768.s3-website.us-east-2.amazonaws.com

> Convierte una predicción de ventas en una meta que cualquier carnicero puede seguir:
> *"Mañana es Nochebuena: ten listos 26 kg de arrachera, no 8."*

---

## El problema

En una distribuidora de carne familiar, que compra y procesa su propio producto, el dueño decide **cada día cuántos kilos tener listos de cada corte**, y lo hace "a ojo".

- Si prepara de más, la carne se queda y se echa a perder. Es **merma**, dinero tirado.
- Si prepara de menos, en quincena, fin de semana o diciembre **no alcanza** y el cliente se va a otra carnicería.

Un modelo de predicción ayuda, pero un número como `36.5` no le dice nada a quien está detrás del mostrador. Lo que necesita es saber **qué hacer**.

Este proyecto nace de la distribuidora de carne de mi familia en el Estado de México, donde trabajo en diciembre.

## La solución

1. **Amazon SageMaker** entrena un modelo (Gradient Boosting) con 2 años de ventas diarias y predice cuántos kg de cada producto se venderán en una fecha.
2. La Lambda calcula la **meta** de cada producto (predicción + 10% de margen, en código para que las cifras sean exactas).
3. **Amazon Bedrock** toma esos números y los convierte en una recomendación en español sencillo: cómo viene el día, la meta de kilos a tener listos por producto (con 10% de margen) y un consejo práctico.
4. El dueño solo elige la fecha en una página web y lee la recomendación.

## Arquitectura

```mermaid
flowchart LR
    U[Dueño de la carnicería] -->|elige fecha| W[Página web<br/>S3]
    W -->|POST fecha| L[AWS Lambda<br/>Python]
    L -->|variables de la fecha| S[SageMaker<br/>endpoint]
    S -->|kg por producto| L
    L -->|predicción + instrucciones| B[Amazon Bedrock]
    B -->|recomendación clara| L
    L --> W
    D[(Ventas históricas<br/>S3)] -->|training job| S
```

| Servicio | Para qué |
|---|---|
| Amazon S3 | Datos de entrenamiento, modelo y página web |
| Amazon SageMaker | Training job (contenedor SKLearn) + endpoint en tiempo real (`ml.c7i.large`) |
| Amazon Bedrock | Amazon Nova Lite convierte la predicción en una recomendación (API Converse) |
| AWS Lambda | Une todo: arma las variables, llama a SageMaker y a Bedrock (Function URL) |
| IAM | Política inline que permite invocar solo el endpoint `copiloto-carnicero` y el modelo Nova Lite |
| CloudWatch | Logs del entrenamiento (MAE) y de la Lambda |

## El modelo

- **Datos:** 2 años de ventas diarias simuladas de 6 productos, con los patrones reales de la distribuidora: más venta en fin de semana, quincena, diciembre y festivos (más carne para asar el 24 y 31 de diciembre).
- **Variables:** producto, día de la semana, día del mes, mes, quincena, festivo.
- **Algoritmo:** `GradientBoostingRegressor` dentro de un `Pipeline` de scikit-learn.
- **Error promedio (MAE):** ~1 kg por producto por día.

## Estructura

```
sagemaker/
  generar_datos.py           # genera el dataset de ventas
  train.py                   # entrenamiento + funciones de inferencia del endpoint
  copiloto_carnicero.ipynb   # entrena y despliega desde SageMaker
lambda/
  lambda_function.py         # SageMaker -> Bedrock
frontend/
  index.html                 # página para el dueño
```

## Cómo desplegarlo

1. **SageMaker:** desde CloudShell, en `sagemaker/`, ejecuta `python3 desplegar.py <ARN_ROL_SAGEMAKER>` (o usa el notebook `copiloto_carnicero.ipynb`). Entrena y crea el endpoint `copiloto-carnicero`.
2. **Lambda** (Python 3.12, timeout 60 s):
   - Pega `lambda/lambda_function.py`.
   - Variables de entorno: `SAGEMAKER_ENDPOINT=copiloto-carnicero` y `BEDROCK_MODEL_ID=<id del modelo>`.
   - Permisos del rol: `sagemaker:InvokeEndpoint` y `bedrock:InvokeModel`.
   - Habilita una **Function URL** (auth NONE, CORS `*`).
3. **Web:** pega la Function URL en `frontend/index.html` (`API_URL`) y súbelo a un bucket S3 con hosting estático.

## Costos y limpieza

- El endpoint `ml.c7i.large` cobra por hora: bórralo al terminar la evaluación.
- El training job dura unos minutos en `ml.m5.large`.
- Para borrar todo: `predictor.delete_endpoint()`, eliminar la Lambda y vaciar los buckets.

## Siguientes pasos

- Entrenar con las ventas reales de la carnicería (exportadas de su sistema de pedidos).
- Agregar clima y eventos locales como variables.
- Enviar la recomendación cada noche por WhatsApp al dueño.
