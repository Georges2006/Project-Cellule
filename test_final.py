import joblib
import pandas as pd
from sklearn.metrics import classification_report

# Chargement des données de test
df_test = pd.read_csv("features_test.csv")

x_test = df_test.drop(columns=["Label"])
y_test = df_test["Label"]

# Chargement des modèles entraînés
modeles = {
    "KNN": joblib.load("knn_best.joblib"),
    "Decision Tree": joblib.load("tree_best.joblib"),
    "SVM": joblib.load("svm_best.joblib"),
    "Random Forest": joblib.load("rf_best.joblib")
}

# Évaluation finale
for nom, modele in modeles.items():
    y_pred = modele.predict(x_test)

    print(f"\n===== {nom} - TEST =====")
    print(classification_report(y_test, y_pred, digits=4))
