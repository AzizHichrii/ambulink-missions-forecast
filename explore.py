import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("missions.csv", parse_dates=["date"])

# 1) Compter les missions par jour et par zone
daily = df.groupby(["date", "zone"]).size().unstack(fill_value=0)

# 2) Compter les missions par semaine (semaine qui commence le lundi)
weekly = daily.resample("W-SUN").sum()

# 3) Moyenne par jour de la semaine
jours = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
dow = daily.groupby(daily.index.dayofweek).mean()
dow.index = jours

# 4) Missions par heure
df["h"] = df["heure"].str[:2].astype(int)
hourly = df.groupby("h").size() / df["date"].nunique()

print("Missions par semaine et par zone :\n", weekly)
print("\nMoyenne par jour de semaine :\n", dow.round(1))

fig, ax = plt.subplots(2, 2, figsize=(14, 9))
weekly.plot(ax=ax[0, 0], marker="o", title="Missions par semaine et par zone")
daily.rolling(7).mean().plot(ax=ax[0, 1], title="Missions par jour (moyenne 7 jours)")
dow.plot(kind="bar", ax=ax[1, 0], title="Moyenne par jour de la semaine")
hourly.plot(kind="bar", ax=ax[1, 1], color="gray", title="Moyenne par heure (toutes zones)")
for a in ax.flat:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("exploration.png", dpi=120)
print("\nGraphique sauvegardé : exploration.png")