# Pokemon Type Predictor

Predicts a Pokemon's **primary type** (e.g. Fire, Water, Grass) from its base stats using multiple ML classifiers.

## Dataset

1025 Pokemon with features: HP, Attack, Defense, Sp. Atk, Sp. Def, Speed, Height, Weight, Generation, Egg Group, Legendary/Mythical flags, and more.

18 target classes (primary types), naturally imbalanced — Water is the most common, Flying the rarest.

## Models & Results

| Model | Top-1 Accuracy | Top-2 Accuracy |
|---|---|---|
| Random Forest | **52.7%** | **66.3%** |
| Gradient Boosting | 52.7% | 64.4% |
| XGBoost | 47.8% | 64.4% |
| Logistic Regression | 43.9% | 59.5% |
| Decision Tree | 34.1% | — |

> **Note:** Predicting type from stats alone is inherently hard — a Charizard (Fire) and a Gyarados (Water) can have very similar stat spreads. 52.7% top-1 accuracy across 18 unbalanced classes (random baseline ~5.5%) is a solid result.

## Feature Engineering

Beyond raw stats, the model uses:
- `Offense` = Attack + Sp.Atk
- `Defense_Index` = Defense + Sp.Def
- `Offense_Defense_Ratio`, `Speed_Offense_Ratio`
- `Bulk` = HP + Defense_Index
- `Special_Bias` = Sp.Atk − Attack (positive = more special-oriented)
- `BMI` = Weight / Height²
- `Has_Type_2` — whether the Pokemon has a secondary type

## Outputs

Running the script produces:
- `confusion_matrix.png` — per-type prediction breakdown
- `feature_importance.png` — top 15 features by importance (Random Forest)

## Run

```bash
pip install -r requirements.txt
python pokemon_type_predictor.py
```
