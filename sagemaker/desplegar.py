"""
Entrena y despliega el modelo en SageMaker desde la terminal (CloudShell).
Hace lo mismo que copiloto_carnicero.ipynb.

Uso (desde la carpeta sagemaker/):
    python3 desplegar.py <ARN_DEL_ROL_DE_SAGEMAKER>
"""
import subprocess
import sys

import sagemaker
from sagemaker.deserializers import JSONDeserializer
from sagemaker.serializers import JSONSerializer
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn

rol = sys.argv[1]
sesion = sagemaker.Session()
bucket = sesion.default_bucket()
print("Región:", sesion.boto_region_name, "| Bucket:", bucket)

# 1. Datos
subprocess.run([sys.executable, "generar_datos.py"], check=True)
datos_s3 = sesion.upload_data("datos/ventas_carniceria.csv", bucket=bucket,
                              key_prefix="copiloto-carnicero/datos")
print("Datos en:", datos_s3)

# 2. Entrenamiento (training job)
estimador = SKLearn(
    entry_point="train.py",
    framework_version="1.2-1",
    py_version="py3",
    instance_type="ml.m5.large",
    instance_count=1,
    role=rol,
    base_job_name="copiloto-carnicero",
    sagemaker_session=sesion,
)
estimador.fit({"train": datos_s3})

# 3. Endpoint serverless
predictor = estimador.deploy(
    serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
    endpoint_name="copiloto-carnicero",
    serializer=JSONSerializer(),
    deserializer=JSONDeserializer(),
)

# 4. Prueba: jueves 24 de diciembre (Nochebuena)
productos = ["Bistec de res", "Arrachera", "Costilla de cerdo", "Carne molida", "Pechuga de pollo", "Chorizo"]
instancias = [{"producto": p, "dia_semana": 3, "dia_mes": 24, "mes": 12, "es_quincena": 0, "es_festivo": 1}
              for p in productos]
print("Predicción 24 dic:", predictor.predict({"instancias": instancias}))
