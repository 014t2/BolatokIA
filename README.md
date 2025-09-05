# Predicción de Puntuaciones en Bolatokis

Este proyecto permite predecir la puntuación de jugadores en partidas de bolatoki utilizando un modelo de Machine Learning (`RandomForestRegressor`). Además, se puede desplegar en una interfaz web con Flask para que los usuarios realicen predicciones sin necesidad de modificar el código.

---

## Estructura del proyecto

```
.
├── modelo.py         # Script para entrenar y guardar el modelo
├── modelo_bolatoki.pkl # Modelo entrenado (se genera al ejecutar modelo.py)
├── app.py            # Aplicación web con Flask para predicciones
├── requirements.txt  # Librerías necesarias para el proyecto
└── README.md         # Este archivo
```

### Descripción de los archivos

- **predict_bolatoki.ipynb**  
  - Obtiene automáticamente los datos de todas las partidas de la API de Bolatoki.  
  - Prepara las características (`features`) para el modelo.  
  - Entrena un modelo `RandomForestRegressor`.  
  - Evalúa el modelo mostrando el RMSE.  
  - Guarda el modelo entrenado en `modelo_bolatoki.pkl` para usarlo en la web.  
  - **No contiene ejemplos de predicción**, ya que las predicciones se harán desde `app.py`.

- **modelo_bolatoki.pkl**  
  - Archivo que contiene el modelo entrenado y listo para hacer predicciones.  
  - Se genera automáticamente al ejecutar `predict_bolatoki.ipynb`.

- **app.py**  
  - Interfaz web creada con Flask.  
  - Permite al usuario seleccionar un jugador, un bolatoki y el número de lanzamientos.  
  - Carga `modelo_bolatoki.pkl` y genera la predicción de puntuación con intervalo de confianza.  
  - Muestra el resultado en pantalla con los nombres y apellidos del jugador y el nombre del bolatoki.

- **requirements.txt**  
  - Contiene todas las librerías necesarias:  
    ```
    requests
    pandas
    numpy
    scikit-learn
    joblib
    flask
    ```
  - Se instala con:  
    ```bash
    pip install -r requirements.txt
    ```

---

## Instalación

1. Clonar el repositorio o descargar los archivos.
2. Crear un entorno virtual (opcional, pero recomendado):  
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux / Mac
   venv\Scripts\activate      # Windows
   ```
3. Instalar librerías necesarias:  
   ```bash
   pip install -r requirements.txt
   ```

---

## Entrenar y guardar el modelo

1. Ejecutar `modelo.py`:
   ```bash
   python modelo.py
   ```
2. Esto generará el archivo `modelo_bolatoki.pkl` que contiene el modelo entrenado.

---

## Ejecutar la aplicación web

1. Ejecutar `app.py`:
   ```bash
   python app.py
   ```
2. Abrir el navegador y acceder a:
   ```
   http://127.0.0.1:5000
   ```
3. Seleccionar jugador, bolatoki y número de lanzamientos.  
4. La aplicación mostrará la predicción de puntuación y el intervalo de confianza.

---

## Notas

- El modelo se entrena usando todas las partidas históricas.  
- Las predicciones se basan en la última puntuación del jugador, la media histórica del jugador y la media del bolatoki.  
- El RMSE indica la desviación típica de las predicciones: cuanto menor, más preciso es el modelo.  
- La interfaz web permite al usuario obtener predicciones sin necesidad de programar ni modificar archivos.

