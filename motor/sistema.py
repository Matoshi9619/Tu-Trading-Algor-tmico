"""
SISTEMA AUTÓNOMO CON FRENO DE IA
================================
Cada día de bolsa, antes del cierre, decide si quedarse invertido en SPY
(acciones de EE. UU.) hasta el cierre del día siguiente, o salir a efectivo.

Cómo decide: un "bosque aleatorio" (modelo de inteligencia artificial) entrenado con
todos los días desde 2004 estima la probabilidad de que SPY suba mañana. Si la
probabilidad supera el umbral (sistema/config.json, 0.53 por defecto) se queda
invertido; si no, sale a efectivo. En el examen de 2012 a 2026 esto redujo la peor
caída de −34% a −28%, a cambio de ganar unos 3 puntos menos al año.

Interruptor: sistema/config.json → "activo": false. Apagado, el sistema pasa a
efectivo y no vuelve a invertir hasta que lo enciendas.

Cuenta: siempre lleva una cuenta ficticia propia (capital_ficticio). Si además
"ejecutar_en_alpaca" es true y existen los secretos ALPACA_KEY y ALPACA_SECRET,
envía la orden a la cuenta de práctica de Alpaca (paper trading).

Uso:
  python motor/sistema.py            decidir (se ejecuta antes del cierre)
  python motor/sistema.py --valorar  solo recalcular resultados (después del cierre)
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(RAIZ, "sistema", "config.json")
ESTADO = os.path.join(RAIZ, "sistema", "decisiones.json")
SALIDA = os.path.join(RAIZ, "docs", "sistema.json")
TICKERS = ["SPY", "QQQ", "TLT", "GLD", "EFA", "IEF", "^VIX"]
COSTO_IDA_VUELTA = 0.0003     # 0.03% por entrar y salir (se cobra la mitad en cada cambio)
SEMILLAS = (1, 2, 3)          # se promedian varios bosques para que no dependa de la suerte de uno
NY = ZoneInfo("America/New_York")


# ------------------------------------------------------------------ datos
def descargar() -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(TICKERS, start="2003-01-01", auto_adjust=False, progress=False, group_by="ticker")
    raw = raw[raw[("SPY", "Close")].notna()].ffill()   # solo días con bolsa abierta
    if len(raw) < 4000:
        sys.exit("No se pudieron descargar suficientes precios.")
    return raw


def rasgos(raw: pd.DataFrame) -> pd.DataFrame:
    """Todo lo que se conoce con el precio de cierre (o el último precio) de cada día."""
    c = lambda t, k="Close": raw[(t, k)]
    spy_c = c("SPY")
    X = pd.DataFrame(index=raw.index)
    r = spy_c.pct_change()
    for n in (1, 2, 3, 5, 10, 20, 60):
        X[f"r{n}"] = spy_c / spy_c.shift(n) - 1
    for n in (5, 20, 50, 200):
        X[f"ma{n}"] = spy_c / spy_c.rolling(n).mean() - 1
    d = spy_c.diff()
    for n in (2, 14):
        up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        X[f"rsi{n}"] = 100 - 100 / (1 + up / dn)
    X["vol20"] = r.rolling(20).std()
    X["rango"] = (c("SPY", "High") - c("SPY", "Low")) / spy_c
    X["ayer_oc"] = spy_c / c("SPY", "Open") - 1
    vix = c("^VIX")
    X["vix"] = vix
    X["vix_ch"] = vix.pct_change()
    X["vix_ma"] = vix / vix.rolling(20).mean() - 1
    for t in ("QQQ", "TLT", "GLD", "EFA", "IEF"):
        X[f"{t}_r1"] = c(t).pct_change()
        X[f"{t}_r5"] = c(t).pct_change(5)
    X["dia_semana"] = raw.index.dayofweek
    return X


def probabilidad_hoy(raw: pd.DataFrame) -> tuple[float, str]:
    """Entrena con toda la historia hasta ayer y estima la probabilidad de que SPY suba mañana."""
    from sklearn.ensemble import RandomForestClassifier
    X = rasgos(raw)
    spy_c = raw[("SPY", "Close")]
    y = (spy_c.shift(-1) / spy_c - 1 > 0).astype(int)
    datos = pd.concat([X, y.rename("y")], axis=1)
    entreno = datos.iloc[:-1].dropna()
    entreno = entreno[entreno.index >= "2004-01-01"]
    hoy = X.iloc[[-1]]
    if hoy.isna().any(axis=None):
        hoy = hoy.fillna(X.iloc[:-1].ffill().iloc[[-1]])
    probs = []
    for s in SEMILLAS:
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features=0.3, n_jobs=-1, random_state=s)
        m.fit(entreno[X.columns], entreno["y"])
        probs.append(m.predict_proba(hoy[X.columns])[0, 1])
    return float(np.mean(probs)), X.index[-1].strftime("%Y-%m-%d")


# ------------------------------------------------------------------ cuenta ficticia
def cargar(ruta, defecto):
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    return defecto


def dia_cerrado(raw: pd.DataFrame) -> pd.Series:
    """Precios de cierre definitivos (quita la fila de hoy si la bolsa aún no cerró)."""
    c = raw[("SPY", "Close")].copy()
    ahora = datetime.now(NY)
    if c.index[-1].date() == ahora.date() and (ahora.hour, ahora.minute) < (16, 5):
        c = c.iloc[:-1]
    return c


def valorar(estado: dict, cierres: pd.Series, capital: float) -> dict:
    """Recalcula la cuenta desde la primera decisión con los cierres reales."""
    dec = estado["decisiones"]
    if not dec:
        return {"curva": [], "valor": capital, "spy": capital}
    fechas = [d.strftime("%Y-%m-%d") for d in cierres.index]
    inicio = min(dec)
    if inicio not in fechas:
        return {"curva": [[inicio, capital, capital]], "valor": capital, "spy": capital}
    i0 = fechas.index(inicio)
    valor, spy_val, pos_prev = capital, capital, 0
    curva = [[inicio, round(valor, 2), round(spy_val, 2)]]
    pos_actual = dec[inicio]["pos"]
    # el costo de la primera entrada se cobra el día de la decisión
    if pos_actual:
        valor *= 1 - COSTO_IDA_VUELTA / 2
        curva[0][1] = round(valor, 2)
    pos_prev = pos_actual
    for i in range(i0 + 1, len(fechas)):
        r = cierres.iloc[i] / cierres.iloc[i - 1] - 1
        valor *= 1 + pos_prev * r
        spy_val *= 1 + r
        hoy = fechas[i]
        pos_hoy = dec[hoy]["pos"] if hoy in dec else pos_prev   # si un día no corrió, mantiene lo de antes
        if pos_hoy != pos_prev:
            valor *= 1 - COSTO_IDA_VUELTA / 2
        pos_prev = pos_hoy
        curva.append([hoy, round(valor, 2), round(spy_val, 2)])
    serie = pd.Series([x[1] for x in curva])
    caida = float((serie / serie.cummax() - 1).min()) if len(serie) else 0.0
    serie_spy = pd.Series([x[2] for x in curva])
    caida_spy = float((serie_spy / serie_spy.cummax() - 1).min()) if len(serie_spy) else 0.0
    return {"curva": curva, "valor": round(valor, 2), "spy": round(spy_val, 2),
            "caida": round(caida, 4), "caida_spy": round(caida_spy, 4)}


# ------------------------------------------------------------------ Alpaca (cuenta de práctica)
def alpaca(pos_deseada: int, precio: float) -> str:
    """Envía la orden a la cuenta de práctica de Alpaca. Devuelve un texto con lo que hizo."""
    import requests
    key, secret = os.environ.get("ALPACA_KEY"), os.environ.get("ALPACA_SECRET")
    if not key or not secret:
        return "Alpaca: faltan los secretos ALPACA_KEY y ALPACA_SECRET; solo se movió la cuenta ficticia."
    base = "https://paper-api.alpaca.markets"
    h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    reloj = requests.get(f"{base}/v2/clock", headers=h, timeout=20).json()
    if not reloj.get("is_open"):
        return "Alpaca: la bolsa está cerrada; no se envió orden."
    ahora = datetime.now(NY)
    if (ahora.hour, ahora.minute) >= (15, 49):
        return "Alpaca: ya pasó la hora límite de órdenes al cierre (3:49 p.m. de Nueva York); no se envió orden."
    # si una ejecución anterior de hoy ya dejó órdenes pendientes, se cancelan para no duplicar
    pendientes = requests.get(f"{base}/v2/orders", headers=h, params={"status": "open", "symbols": "SPY"}, timeout=20)
    if pendientes.status_code == 200:
        for o in pendientes.json():
            requests.delete(f"{base}/v2/orders/{o['id']}", headers=h, timeout=20)
    r = requests.get(f"{base}/v2/positions/SPY", headers=h, timeout=20)
    tiene = int(float(r.json().get("qty", 0))) if r.status_code == 200 else 0
    if pos_deseada == 1 and tiene == 0:
        cuenta = requests.get(f"{base}/v2/account", headers=h, timeout=20).json()
        qty = math.floor(float(cuenta["cash"]) * 0.97 / precio)
        if qty < 1:
            return "Alpaca: no alcanza el efectivo para comprar 1 acción."
        orden = {"symbol": "SPY", "qty": str(qty), "side": "buy", "type": "market", "time_in_force": "cls"}
    elif pos_deseada == 0 and tiene > 0:
        orden = {"symbol": "SPY", "qty": str(tiene), "side": "sell", "type": "market", "time_in_force": "cls"}
    else:
        return f"Alpaca: no hace falta operar (tiene {tiene} acciones de SPY)."
    resp = requests.post(f"{base}/v2/orders", headers=h, json=orden, timeout=20)
    if resp.status_code >= 300:
        return f"Alpaca: la orden fue rechazada ({resp.status_code}): {resp.text[:200]}"
    return f"Alpaca: orden enviada para el cierre: {'comprar' if orden['side'] == 'buy' else 'vender'} {orden['qty']} acciones de SPY."


# ------------------------------------------------------------------ Telegram (avisos al celular)
TELEGRAM = os.path.join(RAIZ, "sistema", "telegram.json")
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
def fecha_txt(iso):
    a, m, d = iso.split("-"); return f"{int(d)} {MESES[int(m) - 1]}"
def usd(x): return "US$ " + f"{x:,.0f}"
def pct(x): return "0.0%" if abs(x) < 0.0005 else f"{x * 100:+.1f}%".replace("-", "−")


def tg_api(metodo, **datos):
    import requests
    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        return None
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{metodo}", json=datos, timeout=20)
        return r.json()
    except Exception as e:
        print("Telegram no respondió:", e)
        return None


def tg_registrar() -> list:
    """Anota a quien le escribió /start al bot (hasta 5 celulares) y quita a quien escribió /salir."""
    reg = cargar(TELEGRAM, {"chats": [], "ultimo_update": 0})
    r = tg_api("getUpdates", offset=reg.get("ultimo_update", 0) + 1, timeout=0)
    if not r or not r.get("ok"):
        print("Telegram rechazó la consulta:", (r or {}).get("description", "sin respuesta"), "· revisa el token guardado en GitHub")
        return reg["chats"]
    yo = (tg_api("getMe") or {}).get("result", {})
    print(f"Telegram: bot @{yo.get('username', '?')} · {len(r['result'])} mensaje(s) nuevo(s).")
    cambio = False
    for u in r["result"]:
        reg["ultimo_update"] = max(reg.get("ultimo_update", 0), u["update_id"]); cambio = True
        m = u.get("message") or {}
        chat, txt = (m.get("chat") or {}).get("id"), (m.get("text") or "").strip().lower()
        if not chat:
            continue
        if txt.startswith("/salir"):
            if chat in reg["chats"]:
                reg["chats"].remove(chat)
            tg_api("sendMessage", chat_id=chat, text="Listo, ya no te enviaré avisos. Escribe /start si quieres volver.")
        elif txt.startswith("/start") and chat not in reg["chats"]:
            if len(reg["chats"]) >= 5:
                tg_api("sendMessage", chat_id=chat, text="Este bot ya tiene el máximo de 5 personas.")
                continue
            reg["chats"].append(chat)
            tg_api("sendMessage", chat_id=chat, text="✅ ¡Conectado! Desde ahora te aviso cada día de bolsa, a la 1:30 p.m., qué decidió Mi sistema autónomo.\n\nEscribe /salir para dejar de recibir avisos.")
    if cambio:
        with open(TELEGRAM, "w", encoding="utf-8") as f:
            json.dump(reg, f, indent=1)
    return reg["chats"]


def tg_enviar(texto: str) -> int:
    enviados = 0
    for chat in tg_registrar():
        r = tg_api("sendMessage", chat_id=chat, text=texto, disable_web_page_preview=True)
        enviados += bool(r and r.get("ok"))
    return enviados


def tg_texto_decision(fecha, d, res, cfg) -> str:
    cab = f"🧠 Mi sistema · {fecha_txt(fecha)}"
    if not cfg.get("activo", True):
        cuerpo = "⏸️ Apagado: todo en efectivo, no invierte."
    elif d["pos"]:
        cuerpo = f"🟢 Se queda invertido hasta el próximo cierre.\nLa IA ve {d['prob']:.0%} de probabilidad de que suba."
    else:
        cuerpo = f"⚪ Sale a efectivo por precaución.\nLa IA ve solo {d['prob']:.0%} de probabilidad de que suba."
    c = cfg.get("capital_ficticio", 10000)
    cuenta = f"Cuenta ficticia: {usd(res['valor'])} ({pct(res['valor'] / c - 1)})\nSin hacer nada: {usd(res['spy'])} ({pct(res['spy'] / c - 1)})"
    return f"{cab}\n\n{cuerpo}\n\n{cuenta}\n\nVer más: https://matoshi9619.github.io/Tu-Trading-Algor-tmico/#sistema"


def guardar_estado(estado):
    os.makedirs(os.path.dirname(ESTADO), exist_ok=True)
    with open(ESTADO, "w", encoding="utf-8") as f:
        json.dump(estado, f, ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--valorar", action="store_true", help="solo recalcular resultados con los cierres")
    ap.add_argument("--telegram-prueba", action="store_true", help="enviar un mensaje de prueba a Telegram")
    ap.add_argument("--precios", help="(pruebas) archivo .pkl con precios en lugar de descargar")
    ap.add_argument("--hoy", help="(pruebas) simular que hoy es esta fecha YYYY-MM-DD")
    args = ap.parse_args()

    cfg = cargar(CONFIG, {"activo": True, "umbral": 0.53, "capital_ficticio": 10000, "ejecutar_en_alpaca": False})
    estado = cargar(ESTADO, {"decisiones": {}, "registro": []})
    raw = pd.read_pickle(args.precios) if args.precios else descargar()
    if args.hoy:
        raw = raw.loc[:args.hoy]

    aviso, nueva = "", None
    ultimo_dia = raw.index[-1].strftime("%Y-%m-%d")
    hoy_ny = args.hoy or datetime.now(NY).strftime("%Y-%m-%d")
    if not args.valorar and ultimo_dia != hoy_ny and estado["decisiones"]:
        # Hoy la bolsa no abrió (feriado) o aún no hay precio de hoy: no se cambia la decisión anterior,
        # porque sería decidir con información que no existía al cierre de ese día.
        print(f"Hoy ({hoy_ny}) no hay precio de bolsa; se mantiene la decisión del {ultimo_dia}.")
        args.valorar = True
    if not args.valorar:
        prob, fecha = probabilidad_hoy(raw)
        precio = float(raw[("SPY", "Close")].iloc[-1])
        if not cfg.get("activo", True):
            pos, motivo = 0, "El sistema está apagado: pasa a efectivo y no invierte."
        elif prob > cfg.get("umbral", 0.53):
            pos, motivo = 1, f"La IA ve una probabilidad de {prob:.0%} de que suba: se queda invertido."
        else:
            pos, motivo = 0, f"La IA ve solo {prob:.0%} de probabilidad de que suba: sale a efectivo por precaución."
        ya = estado["decisiones"].get(fecha)
        if ya and ya["pos"] == pos:
            aviso = "Ya había una decisión para hoy; se mantiene."
        else:
            nueva = fecha          # decisión nueva o distinta: merece aviso
        estado["decisiones"][fecha] = {"pos": pos, "prob": round(prob, 4), "precio": round(precio, 2),
                                       "hora": datetime.now(timezone.utc).strftime("%H:%M UTC"), "motivo": motivo}
        if cfg.get("ejecutar_en_alpaca") and not args.hoy:
            aviso = alpaca(pos, precio)
        estado["registro"] = (estado.get("registro", []) + [f"{fecha} {datetime.now(timezone.utc):%H:%M}Z pos={pos} p={prob:.3f} {aviso}"])[-200:]
        guardar_estado(estado)
        print(f"{fecha}: pos={pos} prob={prob:.3f} · {motivo} {aviso}")

    cierres = dia_cerrado(raw)
    res = valorar(estado, cierres, cfg.get("capital_ficticio", 10000))
    ult = max(estado["decisiones"]) if estado["decisiones"] else None

    # Alarma: hoy hubo bolsa (ya hay precio de cierre de hoy) pero el sistema no decidió.
    falta = None
    cerrado_hoy = cierres.index[-1].strftime("%Y-%m-%d") == hoy_ny
    if args.valorar and cerrado_hoy and cfg.get("activo", True) and estado["decisiones"] and hoy_ny not in estado["decisiones"]:
        falta = hoy_ny
        if estado.get("alarma") != hoy_ny and not args.hoy:
            n = tg_enviar(f"🔴 Alarma · {fecha_txt(hoy_ny)}\n\nHoy el sistema NO decidió (GitHub no lo ejecutó a tiempo).\n"
                          f"Se mantuvo la decisión anterior ({'invertido' if estado['decisiones'][ult]['pos'] else 'en efectivo'}). "
                          "Mañana vuelve a intentarlo solo; no tienes que hacer nada.")
            estado["alarma"] = hoy_ny; guardar_estado(estado)
            print(f"ALARMA: hoy no hubo decisión (aviso enviado a {n} celular(es)).")

    # Resumen semanal: el viernes en la noche (o el último día de bolsa de la semana), una sola vez
    if args.valorar and cerrado_hoy and not args.hoy and estado.get("resumen") != hoy_ny and len(res["curva"]) >= 2:
        d_hoy = cierres.index[-1]
        sig = d_hoy + pd.offsets.BDay(1)
        if d_hoy.weekday() == 4 or sig.isocalendar().week != d_hoy.isocalendar().week:
            curva = res["curva"]
            lunes = (d_hoy - pd.Timedelta(days=d_hoy.weekday())).strftime("%Y-%m-%d")
            antes = [x for x in curva if x[0] < lunes]
            base = antes[-1] if antes else curva[0]
            fin = curva[-1]
            sem_s, sem_p = fin[1] / base[1] - 1, fin[2] / base[2] - 1
            dias = [d for f, d in estado["decisiones"].items() if f >= lunes]
            inv = sum(d["pos"] for d in dias)
            c = cfg.get("capital_ficticio", 10000)
            txt = (f"📊 Resumen de la semana · hasta el {fecha_txt(fin[0])}\n\n"
                   f"🧠 Mi sistema: {pct(sem_s)} esta semana\n🛋️ Sin hacer nada: {pct(sem_p)}\n"
                   f"Estuvo invertido {inv} de {len(dias)} día(s).\n\n"
                   f"Desde que empezó:\nCuenta ficticia: {usd(fin[1])} ({pct(fin[1] / c - 1)})\n"
                   f"Sin hacer nada: {usd(fin[2])} ({pct(fin[2] / c - 1)})\n\n"
                   "Recuerda: en semanas sueltas ganar o perder es casi pura suerte. Lo que importa son los meses.")
            n = tg_enviar(txt)
            estado["resumen"] = hoy_ny; guardar_estado(estado)
            print(f"Resumen semanal enviado a {n} celular(es).")

    if nueva and not args.hoy:
        n = tg_enviar(tg_texto_decision(nueva, estado["decisiones"][nueva], res, cfg))
        print(f"Aviso de Telegram enviado a {n} celular(es)." if os.environ.get("TELEGRAM_TOKEN") else "Telegram sin configurar (falta TELEGRAM_TOKEN).")
    if args.telegram_prueba:
        if not os.environ.get("TELEGRAM_TOKEN"):
            print("Falta el secreto TELEGRAM_TOKEN en GitHub.")
        else:
            n = tg_enviar("🔔 Prueba: los avisos de Mi sistema funcionan.\n\n" + (tg_texto_decision(ult, estado["decisiones"][ult], res, cfg) if ult else ""))
            print(f"Mensaje de prueba enviado a {n} celular(es)." if n else "No hay nadie conectado: abre tu bot en Telegram y toca Iniciar (/start).")

    # Para la competencia de robots y el simulador de la app: misma cuenta, pero desde el 7 oct 2026
    # (inicio de la competencia). Antes del 24 dic son decisiones repetidas sin ver el futuro; después, en vivo.
    umbral = cfg.get("umbral", 0.53)
    def de_probs(ruta):
        return {f: {"pos": int(pr > umbral), "prob": pr} for f, pr in cargar(ruta, {"probs": {}})["probs"].items()}
    repetidas = de_probs(os.path.join(RAIZ, "sistema", "prueba_probs.json"))
    examen = de_probs(os.path.join(RAIZ, "sistema", "historial_ia.json"))
    vivo = estado["decisiones"]
    comp = valorar({"decisiones": {**repetidas, **vivo}}, cierres, 10000)
    larga = valorar({"decisiones": {**examen, **repetidas, **vivo}}, cierres, 10000)
    robot = {"inicio_vivo": min(vivo) if vivo else None,
             "serie": [[f, v] for f, v, _ in comp["curva"]], "valor": comp["valor"],
             "diario": [[f, v] for f, v, _ in larga["curva"][-300:]],
             "pos": vivo[ult]["pos"] if ult else 0} if comp["curva"] else None

    salida = {
        "robot": robot,
        "actualizado": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "activo": bool(cfg.get("activo", True)),
        "umbral": cfg.get("umbral", 0.53),
        "alpaca": bool(cfg.get("ejecutar_en_alpaca")),
        "telegram": bool(cargar(TELEGRAM, {"chats": []})["chats"]),
        "capital": cfg.get("capital_ficticio", 10000),
        "hoy": dict(estado["decisiones"][ult], fecha=ult) if ult else None,
        "falta_decision": falta,
        "decisiones": [dict(v, fecha=k) for k, v in sorted(estado["decisiones"].items())][-40:][::-1],
        **res,
        "prueba_reciente": cargar(os.path.join(RAIZ, "sistema", "prueba_reciente.json"), None),
        # Examen 2012–2026 con el mismo cerebro que usa el sistema (promedio de 3 bosques, umbral 53%)
        "examen": {"desde": "2012", "hasta": "2026", "anual": 0.094, "caida": -0.28,
                   "anual_spy": 0.125, "caida_spy": -0.34, "acierta": 0.547,
                   "acierta_spy": 0.547, "dias_invertido": 0.66, "peor_anio": -0.17, "peor_anio_spy": -0.20},
    }
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Cuenta ficticia: {res['valor']:,.2f} · SPY sin hacer nada: {res['spy']:,.2f}")


if __name__ == "__main__":
    main()
