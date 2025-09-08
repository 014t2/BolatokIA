from flask import Flask, render_template, request
import pandas as pd
import joblib
import requests
from datetime import datetime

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
# Obtener partidas futuras desde la API
# -----------------------------
response = requests.get("https://api.bolatoki.eus/games")
if response.status_code != 200:
    raise Exception("No se pudieron obtener los juegos desde la API")

all_games = response.json()
if isinstance(all_games, dict) and "results" in all_games:
    all_games = all_games["results"]

games_futuras = []

hoy = datetime.now().date()  # fecha actual solo día

for g in all_games:
    fecha_game = pd.to_datetime(g['date']).date()  # solo la fecha
    if fecha_game >= hoy:  # incluir hoy
        # Info del bolatoki
        field_url = f"https://api.bolatoki.eus{g['field']}"
        field_data = requests.get(field_url).json()
        bolatoki_id = field_data["id"]

        # Info del formato
        format_url = f"https://api.bolatoki.eus{g['format']}"
        format_data = requests.get(format_url).json()
        num_runs = format_data["numRuns"]

        games_futuras.append({
            "id": g["id"],
            "fecha": fecha_game.strftime("%Y-%m-%d"),
            "name": g["name"],
            "bolatoki_id": bolatoki_id,
            "bolatoki_name": field_data["name"],
            "num_runs": num_runs
        })

# -----------------------------
# Ruta principal
# -----------------------------
@app.route('/', methods=['GET','POST'])
def index():
    jugadores = sorted(
        df['jugador_id'].unique(),
        key=lambda j: jugadores_dict[j]['jugador_name'].lower()
    )
    resultado = None

    if request.method == 'POST':
        jugador_id = int(request.form['jugador_id'])
        game_id = int(request.form['game_id'])

        # Buscar game seleccionado
        game = next((g for g in games_futuras if g["id"] == game_id), None)
        if not game:
            return "Partida no encontrada", 400

        bolatoki_id = game["bolatoki_id"]
        num_runs = game["num_runs"]

        # Historial del jugador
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

        # ⚡ Limitar la predicción al máximo posible
        max_score = num_runs * 6  # máximo por lanzamiento
        pred = min(pred, max_score)

        jugador = jugadores_dict.get(jugador_id, {'jugador_name':'Desconocido','jugador_surname':''})

        resultado = {
            'jugador': f"{jugador['jugador_name']} {jugador['jugador_surname']}",
            'bolatoki': game["bolatoki_name"],
            'fecha': game["fecha"],
            'prediccion': round(pred)
        }

    return render_template(
        'index.html',
        jugadores=jugadores,
        games=games_futuras,
        resultado=resultado,
        jugadores_dict=jugadores_dict
    )


if __name__ == '__main__':
    app.run(debug=True)
