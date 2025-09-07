from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# -----------------------------
# Cargar modelo, RMSE y datos históricos
# -----------------------------
modelo = joblib.load('modelo.pkl')
rmse = joblib.load('rmse_bolatoki.pkl')
df = pd.read_csv('datos_historicos.csv')

# Diccionarios de nombres
jugadores_dict = df.groupby('jugador_id')[['jugador_name', 'jugador_surname']].last().to_dict('index')
bolatokis_dict = df.groupby('bolatoki_id')['bolatoki_name'].last().to_dict()

mean_general = df['puntuacion'].mean()

# -----------------------------
# Ruta principal
# -----------------------------
@app.route('/', methods=['GET','POST'])
def index():
    jugadores = sorted(
        df['jugador_id'].unique(),
        key=lambda j: jugadores_dict[j]['jugador_name'].lower()
    )
    bolatokis = sorted(
        df['bolatoki_id'].unique(),
        key=lambda b: bolatokis_dict[b].lower()
    )
    resultado = None

    if request.method == 'POST':
        jugador_id = int(request.form['jugador_id'])
        bolatoki_id = int(request.form['bolatoki_id'])
        num_runs = int(request.form['num_runs'])

        j_hist = df[df['jugador_id']==jugador_id]
        j_hist_bol = j_hist[j_hist['bolatoki_id']==bolatoki_id]

        # Features
        media_jugador = j_hist['puntuacion'].mean() if not j_hist.empty else mean_general
        ult_puntuacion = j_hist['puntuacion'].iloc[-1] if not j_hist.empty else mean_general
        media_3 = j_hist['puntuacion'].tail(3).mean() if not j_hist.empty else mean_general
        media_3_bol = j_hist_bol['puntuacion'].tail(3).mean() if not j_hist_bol.empty else media_jugador

        partida = pd.DataFrame([[media_jugador, ult_puntuacion, media_3, media_3_bol, num_runs]],
                               columns=['media_jugador','ultima_puntuacion','media_3_partidas','media_3_bolatoki','num_runs'])

        # Predicción
        pred = modelo.predict(partida)[0]
        z = 1.96
        lower, upper = pred - z*rmse, pred + z*rmse

        jugador = jugadores_dict.get(jugador_id, {'jugador_name':'Desconocido','jugador_surname':''})
        bolatoki = bolatokis_dict.get(bolatoki_id, 'Desconocido')

        resultado = {
            'jugador': f"{jugador['jugador_name']} {jugador['jugador_surname']}",
            'bolatoki': bolatoki,
            'prediccion': round(pred),
            'lower': round(lower),
            'upper': round(upper)
        }

    return render_template('index.html', jugadores=jugadores, bolatokis=bolatokis, resultado=resultado,
                       jugadores_dict=jugadores_dict, bolatokis_dict=bolatokis_dict)


if __name__ == '__main__':
    app.run(debug=True)
