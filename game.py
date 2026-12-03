import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"

def train_ai(path="cars.csv"):
  cars = pd.read_csv(path)
  if "horsepower_imputed" in cars.columns:
    cars = cars[
        cars["horsepower_imputed"].astype(str).str.lower() == "false"
    ].copy()

  cars[TARGET] = (235.215 / cars["mpg"]).round(2)
  cars = cars.dropna(subset=VARIABLES)

  X = cars[VARIABLES]
  y = cars[TARGET]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  modele = LinearRegression()
  modele.fit(X_train, y_train)

  test = cars.loc[X_test.index]
  return (modele, test)

def read_propositions(text):
  text = text.replace(",", ".")
  try:
    valeur = float(text)
    if 1 <= valeur <= 50:
      return valeur
    return None
  except ValueError:
    return None



def compare(proposition_player, proposition_ai, real_value):
  ecart_player = abs(proposition_player - real_value)
  ecart_ai = abs(proposition_ai - real_value)

  if ecart_player < ecart_ai:
    return "player"
  elif ecart_ai < ecart_player:
    return "ai"
  else:
    return "draw"
def play_game(modele, test, nb_rounds=5):
  cars = test.sample(nb_rounds)
  score_player = 0
  score_ai = 0
  errors_player = []
  errors_ai = []

  for manche, (_, car) in enumerate(cars.iterrows(), start=1):

    nom = car["name"] if "name" in car else "Voiture"
    annee = f" ({int(car['model_year'])})" if "model_year" in car else ""
    cylindree = (
        f", {int(car['displacement'])} cm3" if "displacement" in car else ""
    )

    print(
        f"\nManche {manche} : {nom}{annee} - {int(car['weight'])} kg,"
        f" {int(car['horsepower'])} ch{cylindree}"
    )

    prop_player = None
    while prop_player is None:
      saisie = input("Votre estimation (L/100 km) : ")
      prop_player = read_propositions(saisie)
      if prop_player is None:
        print("Veuillez saisir un chiffre entre 1 et 50")

    prop_ai = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]
    real_value = car[TARGET]

    gagnant = compare(prop_player, prop_ai, real_value)
    if gagnant == "player":
      score_player += 1
    elif gagnant == "ai":
      score_ai += 1

    errors_player.append(abs(prop_player - real_value))
    errors_ai.append(abs(prop_ai - real_value))

    print(
        f"Vraie conso : {real_value:.1f} | Vous : {prop_player:.1f} | IA :"
        f" {prop_ai:.1f} -> gagnant : {gagnant}"
    )
    print(f"Score : vous {score_player} - {score_ai} IA")

  print("\nPartie terminée !")
  print(
      "Votre erreur moyenne :"
      f" {sum(errors_player) / len(errors_player):.2f} L/100 km"
  )
  print(
      "Erreur moyenne de l'IA :"
      f" {sum(errors_ai) / len(errors_ai):.2f} L/100 km"
  )

if __name__ == "__main__":
  modele, test = train_ai()
  play_game(modele, test)
