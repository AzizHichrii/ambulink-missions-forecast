import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # graine fixe = mêmes données à chaque exécution

# Période : 3 mois (13 semaines)
dates = pd.date_range("2026-09-01", periods=91, freq="D")

# Nombre moyen de missions par jour pour chaque zone
zones = {"Nord": 12, "Sud": 8, "Centre": 20, "Est": 10, "Ouest": 6}

# Effet du jour de la semaine (lundi=0 ... dimanche=6)
jour_effet = [1.2, 1.1, 1.0, 1.0, 1.3, 0.8, 0.5]

# Heures possibles et leur probabilité (pics à 9h et 17h)
heures = np.arange(24)
poids_h = np.exp(-((heures - 9) ** 2) / 8) + np.exp(-((heures - 17) ** 2) / 8) + 0.05
poids_h /= poids_h.sum()

rows = []
for i, d in enumerate(dates):
    tendance = 1 + 0.003 * i  # légère hausse dans le temps
    for zone, base in zones.items():
        lam = base * jour_effet[d.dayofweek] * tendance
        n = rng.poisson(lam)  # nombre de missions ce jour-là
        for _ in range(n):
            h = rng.choice(heures, p=poids_h)
            m = rng.integers(0, 60)
            rows.append([d.date(), f"{h:02d}:{m:02d}", zone])

df = pd.DataFrame(rows, columns=["date", "heure", "zone"])
df = df.sort_values(["date", "heure"]).reset_index(drop=True)
df.to_csv("missions.csv", index=False)

print(df.head())
print("Total missions :", len(df))
print(df["zone"].value_counts())