from flask import Flask, render_template, request
import pandas as pd
import joblib
import requests
from datetime import datetime

app = Flask(__name__)

# -----------------------------
# Cargar modelo y datos históricos
# -----------------------------
modelo = joblib.load('modelo.pkl')
df = pd.read_csv('datos_historicos.csv')

# Convertir fecha a tz-naive
df['fecha'] = pd.to_datetime(df['fecha']).dt.tz_convert(None)

# Diccionarios de nombres
jugadores_dict = df.groupby('jugador_id')[['jugador_name', 'jugador_surname']].last().to_dict('index')

mean_general = df['puntuacion'].mean()

# -----------------------------
# Función para actualizar df con partidas nuevas desde la API
# -----------------------------
def actualizar_partidas(df):
    response = requests.get("https://api.bolatoki.eus/games")
    if response.status_code != 200:
        return df  # Si falla la API, no se rompe

    all_games = response.json()
    if isinstance(all_games, dict) and "results" in all_games:
        all_games = all_games["results"]

    for g in all_games:
        if 'stakes' not in g:
            continue

        fecha_game = pd.to_datetime(g['date']).tz_localize(None)
        # Solo añadir tiradas que aún no están en df
        if fecha_game > df['fecha'].max():
            # Info del bolatoki
            field_data = requests.get(f"https://api.bolatoki.eus{g['field']}").json()
            bolatoki_id = field_data['id']
            bolatoki_name = field_data['name']

            # Info del formato
            format_data = requests.get(f"https://api.bolatoki.eus{g['format']}").json()
            num_runs = format_data['numRuns']

            for s in g['stakes']:
                jugador = s['player']
                nueva_tirada = {
                    'jugador_id': jugador['id'],
                    'jugador_name': jugador['name'],
                    'jugador_surname': jugador['surname'],
                    'bolatoki_id': bolatoki_id,
                    'bolatoki_name': bolatoki_name,
                    'puntuacion': s['total'],
                    'num_runs': num_runs,
                    'fecha': fecha_game
                }
                df = pd.concat([df, pd.DataFrame([nueva_tirada])], ignore_index=True)

    # Ordenar por jugador y fecha
    df = df.sort_values(['jugador_id', 'fecha']).reset_index(drop=True)
    return df

# -----------------------------
# Preparar lista de games futuros
# -----------------------------
def obtener_games_futuros():
    response = requests.get("https://api.bolatoki.eus/games")
    if response.status_code != 200:
        return []

    all_games = response.json()
    if isinstance(all_games, dict) and "results" in all_games:
        all_games = all_games["results"]

    games_futuras = []
    hoy = datetime.now().date()

    for g in all_games:
        fecha_game = pd.to_datetime(g['date']).date()
        if fecha_game >= hoy:
            field_data = requests.get(f"https://api.bolatoki.eus{g['field']}").json()
            bolatoki_id = field_data['id']
            bolatoki_name = field_data['name']
            format_data = requests.get(f"https://api.bolatoki.eus{g['format']}").json()
            num_runs = format_data['numRuns']

            games_futuras.append({
                "id": g["id"],
                "fecha": fecha_game.strftime("%Y-%m-%d"),
                "name": g["name"],
                "bolatoki_id": bolatoki_id,
                "bolatoki_name": bolatoki_name,
                "num_runs": num_runs
            })
    return games_futuras

# -----------------------------
# Ruta principal
# -----------------------------
@app.route('/', methods=['GET','POST'])
def index():
    global df

    # Actualizar df con nuevas partidas de la API
    df = actualizar_partidas(df)

    jugadores = sorted(
        df['jugador_id'].unique(),
        key=lambda j: jugadores_dict[j]['jugador_name'].lower()
    )

    games_futuras = obtener_games_futuros()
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

        # Historial del jugador hasta la fecha del game
        fecha_game = pd.to_datetime(game['fecha']).tz_localize(None)
        j_hist = df[(df['jugador_id'] == jugador_id) & (df['fecha'] < fecha_game)]
        j_hist_bol = j_hist[j_hist['bolatoki_id'] == bolatoki_id]

        # Features
        media_jugador = j_hist['puntuacion'].mean() if not j_hist.empty else mean_general
        ult_puntuacion = j_hist['puntuacion'].iloc[-1] if not j_hist.empty else mean_general
        media_3 = j_hist['puntuacion'].tail(3).mean() if not j_hist.empty else mean_general
        media_3_bol = j_hist_bol['puntuacion'].tail(3).mean() if not j_hist_bol.empty else media_jugador

        partida = pd.DataFrame([[media_jugador, ult_puntuacion, media_3, media_3_bol, num_runs]],
                               columns=['media_jugador','ultima_puntuacion','media_3_partidas','media_3_bolatoki','num_runs'])

        # Predicción
        pred = modelo.predict(partida)[0]
        max_score = num_runs * 6
        pred = min(pred, max_score)

        jugador = jugadores_dict.get(jugador_id, {'jugador_name':'Desconocido','jugador_surname':''})

        resultado = {
            'jugador': f"{jugador['jugador_name']} {jugador['jugador_surname']}",
            'bolatoki': game["bolatoki_name"],
            'fecha': game["fecha"],
            'prediccion': round(pred)
        }

    return render_template('index.html', jugadores=jugadores, games=games_futuras, resultado=resultado,
                           jugadores_dict=jugadores_dict)

if __name__ == '__main__':
    app.run(debug=True)
