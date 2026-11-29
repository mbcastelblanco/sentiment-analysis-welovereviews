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

# Data Science Project Boilerplate

This boilerplate is designed to kickstart data science projects by providing a basic setup for database connections, data processing, and machine learning model development. It includes a structured folder organization for your datasets and a set of pre-defined Python packages necessary for most data science tasks.

## Structure

The project is organized as follows:

- **`src/app.py`** → Main Python script where your project will run.
- **`src/explore.ipynb`** → Notebook for exploration and testing. Once exploration is complete, migrate the clean code to `app.py`.
- **`src/utils.py`** → Auxiliary functions, such as database connection.
- **`requirements.txt`** → List of required Python packages.
- **`models/`** → Will contain your SQLAlchemy model classes.
- **`data/`** → Stores datasets at different stages:
  - **`data/raw/`** → Raw data.
  - **`data/interim/`** → Temporarily transformed data.
  - **`data/processed/`** → Data ready for analysis.


## ⚡ Initial Setup in Codespaces (Recommended)

No manual setup is required, as **Codespaces is automatically configured** with the predefined files created by the academy for you. Just follow these steps:

1. **Wait for the environment to configure automatically**.
   - All necessary packages and the database will install themselves.
   - The automatically created `username` and `db_name` are in the **`.env`** file at the root of the project.
2. **Once Codespaces is ready, you can start working immediately**.


## 💻 Local Setup (Only if you can't use Codespaces)

**Prerequisites**

Make sure you have Python 3.11+ installed on your machine. You will also need pip to install the Python packages.

**Installation**

Clone the project repository to your local machine.

Navigate to the project directory and install the required Python packages:

```bash
pip install -r requirements.txt
```

**Create a database (if necessary)**

Create a new database within the Postgres engine by customizing and executing the following command:

```bash
$ psql -U postgres -c "DO \$\$ BEGIN 
    CREATE USER my_user WITH PASSWORD 'my_password'; 
    CREATE DATABASE my_database OWNER my_user; 
END \$\$;"
```
Connect to the Postgres engine to use your database, manipulate tables, and data:

```bash
$ psql -U my_user -d my_database
```

Once inside PSQL, you can create tables, run queries, insert, update, or delete data, and much more!

**Environment Variables**

Create a .env file in the root directory of the project to store your environment variables, such as your database connection string:

```makefile
DATABASE_URL="postgresql://<USER>:<PASSWORD>@<HOST>:<PORT>/<DB_NAME>"

#example
DATABASE_URL="postgresql://my_user:my_password@localhost:5432/my_database"
```

## Running the Application

To run the application, execute the app.py script from the root directory of the project:

```bash
python src/app.py
```

## Adding Models

To add SQLAlchemy model classes, create new Python script files within the models/ directory. These classes should be defined according to your database schema.

Example model definition (`models/example_model.py`):

```py
from sqlalchemy.orm import declarative_base
from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

Base = declarative_base()

class ExampleModel(Base):
    __tablename__ = 'example_table'
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(unique=True)
```

## Working with Data

You can place your raw datasets in the data/raw directory, intermediate datasets in data/interim, and processed datasets ready for analysis in data/processed.

To process data, you can modify the app.py script to include your data processing steps, using pandas for data manipulation and analysis.

## Contributors

This template was built as part of the [Data Science and Machine Learning Bootcamp](https://4geeksacademy.com/us/coding-bootcamps/datascience-machine-learning) by 4Geeks Academy by [Alejandro Sanchez](https://twitter.com/alesanchezr) and many other contributors. Learn more about [4Geeks Academy BootCamp programs](https://4geeksacademy.com/us/programs) here.

Other templates and resources like this can be found on the school's GitHub page.