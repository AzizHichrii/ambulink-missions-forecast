# Prévision des missions par zone — semaine suivante

## Objectif
Générer 3 mois de missions fictives (date, heure, zone), prédire le nombre de missions
de la semaine suivante par zone, présenter un graphique et justifier la méthode.

## Données (`generate_data.py` → `missions.csv`)
- 100 % fictives : 01/09/2026 → 30/11/2026 (91 jours), 5 681 missions, 5 zones.
- 1 ligne = 1 mission. Le nombre de missions par jour suit une loi de Poisson avec :
  - un niveau propre à chaque zone (Centre la plus chargée, Ouest la moins),
  - un effet jour de semaine (pic le vendredi, creux le dimanche),
  - une légère tendance à la hausse,
  - des heures concentrées autour de 9h et 17h.

## Méthodes comparées (`forecast.py`)
| Méthode | Idée |
|---|---|
| `naive` | semaine prochaine = dernière semaine |
| `moy4` | moyenne des 4 dernières semaines |
| `poisson` | régression de Poisson : jour de semaine + tendance |

**Évaluation :** backtest glissant sur les 8 dernières semaines (on prédit des semaines
déjà connues), mesure de la MAE (erreur absolue moyenne en missions/semaine/zone).

| Méthode | MAE |
|---|---|
| naive | 8.07 |
| moy4 | 8.70 |
| poisson | 9.12 |

## Choix de la méthode
- On choisit la méthode avec la plus faible erreur au backtest : `naive`. Le choix vient des données, pas d'une intuition.
- Pourquoi des méthodes simples : 13 semaines d'historique, c'est trop peu pour des modèles
  complexes (LSTM, Prophet…), qui risquent de sur-apprendre.
- Pourquoi tester Poisson : le nombre de missions est un comptage, et la loi de Poisson est faite pour ça.
- Les écarts entre méthodes (< 1 mission) sont faibles face au bruit naturel d'une semaine
  (± 10 missions). Les 3 méthodes sont donc comparables. Une marge d'erreur d'environ 95 %
  (±1,96·√prédiction) est donnée pour chaque zone.

## Résultat (`predictions.csv`, `forecast.png`)
Semaine du 01/12 au 07/12/2026 :

| Zone | Prédiction | Intervalle |
|---|---|---|
| Centre | 156 | 132 – 180 |
| Nord | 97 | 78 – 116 |
| Est | 89 | 71 – 107 |
| Sud | 64 | 48 – 80 |
| Ouest | 47 | 34 – 60 |
| **Total** | **453** | |

![Prévision](forecast.png)

## Limites et améliorations
- Historique court (13 semaines), donc la sélection de la méthode est sensible au hasard.
- Avec plus de données : ajouter les jours fériés, la météo et les événements, puis tester des modèles plus riches.
- Prévoir par jour et par heure pour planifier les équipes.

## Lancer le projet
```bash
pip install -r requirements.txt
python generate_data.py
python explore.py
python forecast.py
```