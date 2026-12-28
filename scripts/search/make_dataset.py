#!/usr/bin/env python3
"""Builds the search data from the OBDex trouble-code database (CC0). No user data.

  corpus.jsonl     9,340 short documents: code, title, causes and symptoms (no description)
  fragments.jsonl  2,000 passages of about 700 characters: whole entries joined, cut at 1,500
  queries.jsonl    300 English questions (first sentence of the description, without code or title)
                   + 70 Spanish questions written for this test; each one with its code

The generated files are already in data/search.

    python3 scripts/search/make_dataset.py <obdex.dtcdb> <output folder>
"""
import json
import random
import re
import sys
from pathlib import Path

ES = [
    ("P0300", "el motor falla en varios cilindros al azar y la luz de check engine parpadea"),
    ("P0301", "falla de encendido en el cilindro 1, el auto vibra en ralentí"),
    ("P0304", "detecta fallo de combustión en el cilindro cuatro"),
    ("P0171", "mezcla pobre en el banco 1, el motor tiene poca fuerza y tironea"),
    ("P0172", "mezcla demasiado rica en el banco 1, huele a nafta y consume mucho"),
    ("P0420", "el catalizador del banco 1 no está funcionando bien, eficiencia baja"),
    ("P0430", "eficiencia del catalizador por debajo del umbral en el banco 2"),
    ("P0128", "el motor tarda mucho en calentar, el termostato se queda abierto"),
    ("P0117", "el sensor de temperatura del refrigerante marca señal baja"),
    ("P0118", "temperatura del refrigerante con entrada alta en el sensor"),
    ("P0101", "el caudalímetro MAF da lecturas fuera de rango"),
    ("P0102", "señal baja del sensor de flujo de masa de aire"),
    ("P0113", "sensor de temperatura del aire de admisión con señal alta"),
    ("P0122", "sensor de posición del acelerador (mariposa) con señal baja"),
    ("P0130", "falla en el circuito de la sonda lambda delantera del banco 1"),
    ("P0135", "el calefactor de la sonda de oxígeno banco 1 sensor 1 no funciona"),
    ("P0141", "el calentador del sensor de oxígeno después del catalizador falla"),
    ("P0335", "no hay señal del sensor de posición del cigüeñal y el auto no arranca"),
    ("P0340", "falla del sensor del árbol de levas, cuesta arrancar"),
    ("P0016", "la sincronización entre cigüeñal y árbol de levas no coincide, posible cadena estirada"),
    ("P0011", "el variador de fase de la leva de admisión está demasiado adelantado"),
    ("P0325", "sensor de detonación (picado) con falla en el circuito"),
    ("P0400", "problema en el flujo de recirculación de gases de escape EGR"),
    ("P0401", "flujo de EGR insuficiente"),
    ("P0402", "la válvula EGR deja pasar demasiado flujo"),
    ("P0440", "falla en el sistema de evaporación de combustible EVAP"),
    ("P0442", "pérdida chica en el sistema EVAP, la tapa del tanque está floja"),
    ("P0455", "fuga grande en el sistema de control de emisiones evaporativas"),
    ("P0456", "fuga muy pequeña en el EVAP"),
    ("P0505", "el control de ralentí no funciona y el motor se para en ralentí"),
    ("P0506", "las revoluciones de ralentí están más bajas de lo esperado"),
    ("P0507", "ralentí más alto de lo normal"),
    ("P0562", "voltaje del sistema bajo, la batería o el alternador no cargan"),
    ("P0563", "voltaje del sistema demasiado alto"),
    ("P0500", "el sensor de velocidad del vehículo no manda señal y el velocímetro no anda"),
    ("P0700", "la caja automática tiene una falla y el módulo de transmisión pidió encender la luz"),
    ("P0715", "sensor de velocidad de entrada de la turbina de la caja con falla"),
    ("P0730", "relación de marcha incorrecta en la transmisión"),
    ("P0740", "falla en el circuito del embrague del convertidor de par"),
    ("P0217", "el motor se recalentó, temperatura excesiva del refrigerante"),
    ("P0234", "sobrealimentación del turbo, presión excesiva"),
    ("P0299", "el turbo no da presión suficiente, baja potencia"),
    ("P0087", "presión del riel de combustible demasiado baja"),
    ("P0088", "presión del riel de combustible demasiado alta"),
    ("P0190", "sensor de presión del riel de combustible con falla en el circuito"),
    ("P0201", "falla en el circuito del inyector del cilindro 1"),
    ("P0230", "circuito primario de la bomba de combustible con falla"),
    ("P0351", "la bobina de encendido A tiene el circuito de control abierto"),
    ("P0380", "falla en el circuito de las bujías de precalentamiento del diésel"),
    ("P0480", "el electroventilador de refrigeración 1 no funciona"),
    ("P0520", "sensor de presión de aceite del motor con falla"),
    ("P0606", "falla interna del procesador de la computadora del motor"),
    ("P0601", "error de memoria (checksum) en el módulo de control"),
    ("U0100", "se perdió la comunicación con la computadora del motor ECM/PCM"),
    ("U0101", "sin comunicación con el módulo de la transmisión TCM"),
    ("U0121", "perdió comunicación con el módulo del ABS"),
    ("U0140", "sin comunicación con el módulo de carrocería BCM"),
    ("U0001", "el bus CAN de alta velocidad tiene falla de comunicación"),
    ("P2135", "las señales de los dos sensores de posición del pedal/mariposa no coinciden"),
    ("P2187", "sistema demasiado pobre en ralentí, banco 1"),
    ("P2096", "corrección de combustible post-catalizador demasiado pobre, banco 1"),
    ("P0463", "el sensor del nivel de combustible marca señal alta"),
    ("P0068", "la presión del múltiple no coincide con la posición de la mariposa"),
    ("P0106", "sensor MAP de presión absoluta del múltiple con lecturas fuera de rango"),
    ("P2004", "las aletas del múltiple de admisión quedaron trabadas abiertas, banco 1"),
    ("P0446", "falla en el circuito de la válvula de ventilación del sistema EVAP"),
    ("P0491", "el sistema de aire secundario tiene flujo insuficiente, banco 1"),
    ("P0597", "circuito del calefactor del termostato abierto"),
    ("P0571", "falla en el interruptor del freno"),
    ("C0035", "sensor de velocidad de la rueda delantera izquierda con falla"),
]


def short_doc(code, e):
    title, _desc, causes, symptoms = e[0], e[1], e[2], e[3]
    c = "; ".join(x[1] for x in causes)
    s = "; ".join(symptoms)
    return f"{code} — {title}\nCauses: {c}\nSymptoms: {s}"


def full_entry(code, e):
    return f"{short_doc(code, e)}\nDescription: {e[1]}"


def first_sentence(t):
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    return (m.group(1) if m else t).strip()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    codes = json.loads(src.read_text())["codes"]
    keys = sorted(codes)
    with open(out / "corpus.jsonl", "w") as f:
        for k in keys:
            f.write(json.dumps({"id": k, "text": short_doc(k, codes[k])}, ensure_ascii=False) + "\n")

    rnd = random.Random(42)
    # Passages: whole entries joined up to ~700 characters (1,500 at most).
    frags, order = [], keys[:]
    rnd.shuffle(order)
    i = 0
    while len(frags) < 2000:
        target = rnd.randint(100, 700)
        buf = ""
        while len(buf) < target:
            buf += full_entry(order[i % len(order)], codes[order[i % len(order)]]) + "\n\n"
            i += 1
        frags.append(buf.strip()[:1500])
    with open(out / "fragments.jsonl", "w") as f:
        for n, t in enumerate(frags):
            f.write(json.dumps({"id": f"frag{n}", "text": t}, ensure_ascii=False) + "\n")

    elig = [k for k in keys if codes[k][-1] == "c" and len(codes[k][1]) >= 60]
    picked = rnd.sample(elig, 300)
    qs = []
    for k in picked:
        title = codes[k][0]
        q = first_sentence(codes[k][1])
        q = re.sub(re.escape(k), "", q, flags=re.I)
        q = re.sub(re.escape(title), "this fault", q, flags=re.I)
        q = re.sub(r"\s+", " ", q).strip()
        qs.append({"qid": f"en-{k}", "lang": "en", "query": q, "gold": k})
    for k, q in ES:
        assert k in codes, k
        qs.append({"qid": f"es-{k}", "lang": "es", "query": q, "gold": k})
    with open(out / "queries.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    lens = [len(t) for t in frags]
    print(f"corpus {len(keys)}  passages {len(frags)} (mean {sum(lens)/len(lens):.0f} chars)  questions {len(qs)}")


if __name__ == "__main__":
    main()
