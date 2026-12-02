import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv("missions.csv", parse_dates=["date"])
daily = df.groupby(["date", "zone"]).size().unstack(fill_value=0).asfreq("D", fill_value=0)
zones = daily.columns

# --- 3 méthodes : chacune reçoit l'historique d'une zone et prédit le total des 7 jours suivants ---
def naive(hist):
    return hist.iloc[-7:].sum()

def moy4(hist):
    return hist.iloc[-28:].sum() / 4

def poisson(hist):
    d = pd.DataFrame({"y": hist.values, "t": np.arange(len(hist)), "dow": hist.index.dayofweek})
    model = smf.glm("y ~ C(dow) + t", data=d, family=sm.families.Poisson()).fit()
    futur = pd.date_range(hist.index[-1] + pd.Timedelta(days=1), periods=7)
    f = pd.DataFrame({"t": np.arange(len(hist), len(hist) + 7), "dow": futur.dayofweek})
    return model.predict(f).sum()

methodes = {"naive": naive, "moy4": moy4, "poisson": poisson}

# --- Backtest : on cache les 8 dernières semaines une par une et on compare ---
rows = []
for k in range(8, 0, -1):
    cut = len(daily) - 7 * k
    for z in zones:
        hist = daily[z].iloc[:cut]
        reel = daily[z].iloc[cut:cut + 7].sum()
        for nom, f in methodes.items():
            rows.append([k, z, nom, f(hist), reel])
bt = pd.DataFrame(rows, columns=["k", "zone", "methode", "pred", "reel"])
bt["erreur"] = (bt["pred"] - bt["reel"]).abs()
mae = bt.groupby("methode")["erreur"].mean().sort_values()
print("MAE (erreur moyenne, missions/semaine/zone) :\n", mae.round(2))
best = mae.index[0]
print("\nMeilleure méthode :", best)

# --- Prédiction de la semaine suivante ---
debut = daily.index[-1] + pd.Timedelta(days=1)
fin = debut + pd.Timedelta(days=6)
pred = pd.Series({z: methodes[best](daily[z]) for z in zones})
marge = 1.96 * np.sqrt(pred)  # intervalle ~95 % (variance de Poisson = moyenne)
res = pd.DataFrame({"prediction": pred.round(), "bas": (pred - marge).round(),
                    "haut": (pred + marge).round()}).astype(int)
print(f"\nPrédiction du {debut.date()} au {fin.date()} :\n", res)
print("Total :", res["prediction"].sum())
res.to_csv("predictions.csv", index_label="zone")

# --- Graphique : historique par blocs de 7 jours + prédiction ---
bloc = (len(daily) - 1 - np.arange(len(daily))) // 7
weekly = daily.groupby(bloc).sum().sort_index(ascending=False)
weekly.index = [daily.index[bloc == b][0] for b in weekly.index]

fig, axes = plt.subplots(1, len(zones), figsize=(18, 4))
for ax, z in zip(axes, zones):
    ax.plot(weekly.index, weekly[z], marker="o", label="Historique")
    p = res.loc[z]
    ax.errorbar([debut], [p["prediction"]],
                yerr=[[p["prediction"] - p["bas"]], [p["haut"] - p["prediction"]]],
                fmt="s", color="red", capsize=5, label="Prédiction")
    ax.set_title(f"{z} : {p['prediction']} missions")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Missions / semaine")
axes[0].legend()
fig.suptitle(f"Prévision semaine du {debut.date()} au {fin.date()} (méthode : {best})")
plt.tight_layout()
plt.savefig("forecast.png", dpi=120)
print("\nGraphique sauvegardé : forecast.png")