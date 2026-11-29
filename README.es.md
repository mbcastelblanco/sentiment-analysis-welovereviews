# 🧠 Análisis de Sentimiento en Reseñas de Clientes — WeLoveReviews

Proyecto de ingeniería de IA (4Geeks Academy): integrar un modelo preentrenado de Hugging Face para comprobar si el **sentimiento escrito** de 500 reseñas de un café (Harbor House Café) coincide con su **puntuación media de 4.5★**.

> 📓 El análisis completo, con todas las salidas, está en [`src/explore.ipynb`](src/explore.ipynb). El notebook es el documento de comunicación del proyecto.

## 🎯 Resultado en una frase

**Sí, el texto respalda el 4.5.** La pequeña diferencia viene de un error del modelo, no de los clientes. El hallazgo que merece la pena contarle al negocio es que **el 14 % de las reseñas de 4–5★ se quejan del servicio**.

| Banda | Según estrellas | Según el texto (modelo) | Modelo corregido* |
|---|---|---|---|
| Positivo | 86.4 % | 82.4 % | 85.6 % |
| Neutral | 7.6 % | 8.2 % | 8.2 % |
| Negativo | 6.0 % | 9.4 % | 6.2 % |
| **Media** | **4.50 ★** | **4.40 ★** | — |

\* Reclasificando los 16 falsos negativos, que una lectura humana identifica como positivos.

![Desglose de sentimiento vs 4.5](docs/evidencias/05_desglose_vs_4_5.png)

## 🔍 Hallazgo principal: los falsos negativos

- **16 de 432** reseñas de 4–5★ fueron clasificadas como negativas (1–2★).
- La hipótesis inicial (las reseñas mixtas, del tipo *"queja… but the food made up for it"*) quedó **refutada**: solo 2 de los 16 lo son.
- El patrón real es de **vocabulario**: 12 de los 16 contienen *"Every dish was bursting with flavor"*. En reseñas de productos, *"bursting"* significa que algo revienta. Los otros 4 contienen *"accommodate my allergy"*.
- **Verificado con un experimento**: la frase sola recibe 1★, y al quitarla, **12 de 12** falsos negativos pasan a 4–5★.
- En los errores el modelo duda: su confianza media es de 0.38, frente a 0.74 cuando acierta.

## 🛠️ Pasos realizados

1. **Preparación del entorno**: fork del template de 4Geeks en una cuenta personal, Codespace en Python 3.13 y rama `feature/sentiment-analysis`.
2. **Datos**: `reviews.csv` (500 reseñas) en `data/raw/`. Sin nulos ni IDs duplicados.
3. **EDA**: distribución de ratings, longitud de los textos, detección de 90 reseñas mixtas e incoherencias en el propio rating humano.
4. **Limpieza mínima justificada**: solo `strip()`. No se eliminan duplicados ni stopwords (*"but"* es una señal de contraste).
5. **Modelo**: [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment), cargado **una sola vez** con `pipeline()` y **fijado** al commit `8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d`. Los pesos no se suben al repo.
6. **Inferencia** de las 500 reseñas por lotes y mapeo a bandas (1–2★ Negativo · 3★ Neutral · 4–5★ Positivo).
7. **Comparación con el 4.5**: distribución, medias y matriz rating humano vs predicción.
8. **Falsos negativos**: identificación, frases compartidas, confianza del modelo y experimento de verificación.
9. **Revisión manual** de 18 reseñas, en una muestra estratificada: 12 correctas, 4 falsos negativos y 2 discutibles.
10. **Conclusiones** en lenguaje claro para la account manager.
11. **Producción**: `src/app.py` reproduce la inferencia y genera `data/processed/reviews_with_sentiment.csv`.
12. **Dependencias fijadas** con `==` en `requirements.txt` (torch CPU, transformers e ipykernel incluidos).

## ▶️ Cómo reproducirlo

```bash
pip install -r requirements.txt
python src/app.py
```

Después, abre `src/explore.ipynb` y ejecuta todas las celdas.

## 📸 Evidencias del proceso

| # | Evidencia | Qué demuestra |
|---|---|---|
| 00 | [Fork del repositorio](docs/evidencias/00_fork_repositorio.png) | Fork público en cuenta personal |
| 01 | [Dataset cargado](docs/evidencias/01_dataset_cargado.png) | 500 reseñas, Python 3.13 y rama de trabajo |
| 02 | [Revisión del modelo fijada](docs/evidencias/02_modelo_revision_fijada.png) | Commit del modelo comprobado en Hugging Face |
| 03 | [Dependencias fijadas](docs/evidencias/03_requirements_fijados.png) | `requirements.txt` con versiones exactas |
| 04 | [Ruta de producción](docs/evidencias/04_app_produccion.png) | `app.py` genera el CSV enriquecido |
| 05 | [Desglose vs 4.5](docs/evidencias/05_desglose_vs_4_5.png) | Distribución de sentimiento comparada |
| 06 | [Matriz de confusión](docs/evidencias/06_matriz_confusion.png) | Dónde discrepan modelo y rating |
| 07 | [Falsos negativos](docs/evidencias/07_falsos_negativos.png) | Los 16 casos identificados |

---

> 📦 **A continuación se conserva, sin cambios, el contenido original de la plantilla de 4Geeks Academy.**

---

# Plantilla de Proyecto de Ciencia de Datos

Esta plantilla está diseñada para impulsar proyectos de ciencia de datos proporcionando una configuración básica para conexiones de base de datos, procesamiento de datos, y desarrollo de modelos de aprendizaje automático. Incluye una organización estructurada de carpetas para tus conjuntos de datos y un conjunto de paquetes de Python predefinidos necesarios para la mayoría de las tareas de ciencia de datos.

## Estructura

El proyecto está organizado de la siguiente manera:

- **`src/app.py`** → Script principal de Python donde correrá tu proyecto.
- **`src/explore.ipynb`** → Notebook para exploración y pruebas. Una vez finalizada la exploración, migra el código limpio a `app.py`.
- **`src/utils.py`** → Funciones auxiliares, como conexión a bases de datos.
- **`requirements.txt`** → Lista de paquetes de Python necesarios.
- **`models/`** → Contendrá tus clases de modelos SQLAlchemy.
- **`data/`** → Almacena los datasets en diferentes etapas:
  - **`data/raw/`** → Datos sin procesar.
  - **`data/interim/`** → Datos transformados temporalmente.
  - **`data/processed/`** → Datos listos para análisis.


## ⚡ Configuración Inicial en Codespaces (Recomendado)

No es necesario realizar ninguna configuración manual, ya que **Codespaces se configura automáticamente** con los archivos predefinidos que ha creado la academia para ti. Simplemente sigue estos pasos:

1. **Espera a que el entorno se configure automáticamente**.
   - Todos los paquetes necesarios y la base de datos se instalarán por sí mismos.
   - El `username` y `db_name` creados automáticamente están en el archivo **`.env`** en la raíz del proyecto.
2. **Una vez que Codespaces esté listo, puedes comenzar a trabajar inmediatamente**.


## 💻 Configuración en Local (Solo si no puedes usar Codespaces)

**Prerrequisitos**

Asegúrate de tener Python 3.11+ instalado en tu máquina. También necesitarás pip para instalar los paquetes de Python.

**Instalación**

Clona el repositorio del proyecto en tu máquina local.

Navega hasta el directorio del proyecto e instala los paquetes de Python requeridos:

```bash
pip install -r requirements.txt
```

**Crear una base de datos (si es necesario)**

Crea una nueva base de datos dentro del motor Postgres personalizando y ejecutando el siguiente comando: 

```bash
$ psql -U postgres -c "DO \$\$ BEGIN 
    CREATE USER mi_usuario WITH PASSWORD 'mi_contraseña'; 
    CREATE DATABASE mi_base_de_datos OWNER mi_usuario; 
END \$\$;"
```
Conéctate al motor Postgres para usar tu base de datos, manipular tablas y datos: 

```bash
$ psql -U mi_usuario -d mi_base_de_datos
```

¡Una vez que estés dentro de PSQL podrás crear tablas, hacer consultas, insertar, actualizar o eliminar datos y mucho más!

**Variables de entorno**

Crea un archivo .env en el directorio raíz del proyecto para almacenar tus variables de entorno, como tu cadena de conexión a la base de datos:

```makefile
DATABASE_URL="postgresql://<USUARIO>:<CONTRASEÑA>@<HOST>:<PUERTO>/<NOMBRE_BD>"

#example
DATABASE_URL="postgresql://mi_usuario:mi_contraseña@localhost:5432/mi_base_de_datos"
```

## Ejecutando la Aplicación

Para ejecutar la aplicación, ejecuta el script app.py desde la raíz del directorio del proyecto:

```bash
python src/app.py
```

## Añadiendo Modelos

Para añadir clases de modelos SQLAlchemy, crea nuevos archivos de script de Python dentro del directorio models/. Estas clases deben ser definidas de acuerdo a tu esquema de base de datos.

Definición del modelo de ejemplo (`models/example_model.py`):

```py
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

Base = declarative_base()

class ExampleModel(Base):
    __tablename__ = 'example_table'
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(unique=True)
```

## Trabajando con Datos

Puedes colocar tus conjuntos de datos brutos en el directorio data/raw, conjuntos de datos intermedios en data/interim, y los conjuntos de datos procesados listos para el análisis en data/processed.

Para procesar datos, puedes modificar el script app.py para incluir tus pasos de procesamiento de datos, utilizando pandas para la manipulación y análisis de datos.

## Contribuyentes

Esta plantilla fue construida como parte del [Data Science and Machine Learning Bootcamp](https://4geeksacademy.com/us/coding-bootcamps/datascience-machine-learning) de 4Geeks Academy por [Alejandro Sanchez](https://twitter.com/alesanchezr) y muchos otros contribuyentes. Descubre más sobre [los programas BootCamp de 4Geeks Academy](https://4geeksacademy.com/us/programs) aquí.

Otras plantillas y recursos como este se pueden encontrar en la página de GitHub de la escuela.