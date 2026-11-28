import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd
import torch 
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import entropy as scipy_entropy
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
from sklearn import tree
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.feature_selection import RFE
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
import joblib

#PréProcessing
###################################################
df_train = pd.read_csv("features_train.csv" , sep = ',')
df_test = pd.read_csv("features_test.csv" , sep = ",")
df_validation = pd.read_csv("features_validation.csv" , sep=",")

print("Statistique train")

print(df_train.shape)
print(df_train.info())
print(df_train.head())
print(df_train.describe())
print(df_train.isnull().sum())

print("Statistique test")
print(df_test.shape)
print(df_test.info())
print(df_test.head())
print(df_test.describe())
print(df_test.isnull().sum())

print("Statistique validation")
print(df_validation.shape)
print(df_validation.info())
print(df_validation.head())
print(df_validation.describe())
print(df_validation.isnull().sum())

###########################################
#Entrainement
##########################################
y_train = df_train['Label']
x_train= df_train.drop('Label' , axis =1)

y_validation = df_validation['Label']
x_validation = df_validation.drop('Label' , axis =1)

y_test = df_test['Label']
x_test = df_test.drop('Label' , axis =1)

print(x_train.shape)
print(x_validation.shape)
print(x_test.shape)

# Le test statistique ANOVA (Analyse de la Variance).
# Ce test évalue si la moyenne d'une caractéristique varie de manière statistiquement significative entre les 9 différentes classes de cellules. Plus le F-score est élevé, plus la caractéristique est jugée discriminante.

#Selection des meilleurs features avec ANOVA
#selector_kbest = SelectKBest(f_classif , k =7)
#x_train = selector_kbest.fit_transform(x_train , y_train)

#Appliquer les 7 features sélectionné à validation et test
#x_validation = selector_kbest.transform(x_validation)
#x_test = selector_kbest.transform(x_test)
#print(x_train.shape)
#print(x_validation.shape)
#print(x_test.shape)

#Standardisation
#scaler = StandardScaler()
#x_train_scale = scaler.fit_transform(x_train)

#Application sur x_validation et x_test
#x_test_scale = scaler.transform(x_test)
#x_validation_scale = scaler.transform(x_validation)


# Choix des modèles( KNN , Decision Tree Classifier , SVM , Ramdom Forest Classifier)
#Utilisation de GirdSearchCV  pour le choix des paramètres et validation croisée
############## KNN (clf1) #######################
# Pipeline : standardisation + KNN
pipeline_knn = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

kf = StratifiedKFold(n_splits = 10 , shuffle = True , random_state = 42)


parameters_knn ={
    'knn__n_neighbors':list(range(1 , 31)),
    'knn__weights':['uniform', 'distance'],
    'knn__metric':['euclidean' , 'manhattan']
    
}

#Grid search for hyperparameters
knn  = GridSearchCV(
    estimator = pipeline_knn,
    param_grid = parameters_knn,
    cv =kf,
    scoring ='f1_macro',
    n_jobs = -1
)

# entraînement
knn.fit(x_train, y_train)

# meilleur modèle
print("Best params:", knn.best_params_)
print("Best CV score:", knn.best_score_)

# prédiction
y_pred_knn = knn.predict(x_validation)

# évaluation
print(metrics.classification_report(y_validation, y_pred_knn))

#Sauvegarde
joblib.dump(knn.best_estimator_, "knn_best.joblib")

############### Décision Tree Classifier ######################

d_tree = tree.DecisionTreeClassifier( random_state = 42)

num_folds = 10
kf = StratifiedKFold(n_splits = num_folds , shuffle = True , random_state = 42)
parameters_d_tree = {
    'criterion': ['gini', 'entropy'],
    'splitter': ['best', 'random'],
    'max_depth': [3, 5, 10, 20, None],
    'min_samples_split': [2, 5, 10,50]
}

# Grid Search
d_tree = GridSearchCV(
    estimator=d_tree,
    param_grid=parameters_d_tree,
    cv=kf,
    scoring='f1_macro',
    n_jobs = -1
)

# Entrainement
d_tree.fit(x_train, y_train)

# Meilleur modèle
print("Meilleur Paramètres:", d_tree.best_params_)

# Prédiction
y_pred_d_tree = d_tree.predict(x_validation)

# Évaluation
print(metrics.classification_report(y_validation, y_pred_d_tree))
#Sauvegarde

joblib.dump(d_tree.best_estimator_, "tree_best.joblib")

#################### SVM ######################
# Pipeline : standardisation + KNN
pipeline_svm = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC())
])

kf = StratifiedKFold(n_splits = 10 , shuffle = True , random_state = 42)
parameters_svm = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1, 0.01, 0.001]},
]

svm= GridSearchCV(
     estimator=pipeline_svm,
    param_grid=parameters_svm,
    cv=kf,
    scoring="f1_macro",
    n_jobs=2,
    pre_dispatch=2,
    verbose=2
)

svm.fit(x_train, y_train)
print("Best params:", svm.best_params_)
print("Best CV score:", svm.best_score_)

y_pred_svm = svm.predict(x_validation)

print(metrics.classification_report(y_validation, y_pred_svm))

#Sauvegarde
joblib.dump(svm.best_estimator_, "svm_best.joblib")

################### Random Forest ###################
rf = RandomForestClassifier(
    random_state = 42
)

kf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
parameters_rf = {
    'n_estimators': randint(100, 500),
    'max_depth': [None, 10, 20, 30, 40],
    'min_samples_split': randint(2, 15),
    'min_samples_leaf': randint(1, 8),
    'max_features': ['sqrt', 'log2'],
    'criterion': ['gini', 'entropy']
}

rf = RandomizedSearchCV(
    estimator=rf,
    param_distributions=parameters_rf,
    n_iter=20,              
    scoring='f1_macro',
    cv=kf,
    n_jobs=-1,
    random_state=42,
    verbose=1
)

# Entraînement
rf.fit(x_train, y_train)

# Meilleurs paramètres
print("Best parameters:")
print(rf.best_params_)

print("\nBest CV f1_macro:")
print(rf.best_score_)

# Prédictions
y_pred_rf = rf.predict(x_validation)

# Évaluation
print("\nClassification Report:")
print(metrics.classification_report(y_validation, y_pred_rf))

#Sauvegarde
joblib.dump(rf.best_estimator_, "rf_best.joblib")

#Comparaison des scores
from sklearn.metrics import f1_score, accuracy_score

resultats = pd.DataFrame({
    "Modele": ["KNN", "Decision Tree", "SVM", "Random Forest"],

    "F1_macro_CV": [
        knn.best_score_,
        d_tree.best_score_,
        svm.best_score_,
        rf.best_score_
    ],

    "F1_macro_validation": [
        f1_score(y_validation, y_pred_knn, average="macro"),
        f1_score(y_validation, y_pred_d_tree, average="macro"),
        f1_score(y_validation, y_pred_svm, average="macro"),
        f1_score(y_validation, y_pred_rf, average="macro")
    ],

    "Accuracy_validation": [
        accuracy_score(y_validation, y_pred_knn),
        accuracy_score(y_validation, y_pred_d_tree),
        accuracy_score(y_validation, y_pred_svm),
        accuracy_score(y_validation, y_pred_rf)
    ]
})

print(resultats.round(4))


############### PHASE DE TEST ################

#knn
#y_pred_knn_test = knn.predict(x_test)

# Évaluation sur les vraies classes du test
#print("knn - TEST")
#print(metrics.classification_report(
   # y_test,
   # y_pred_knn_test,
    #digits=4
#))
#Decision Tree
#y_pred_d_tree_test = d_tree.predict(x_test)
#print("Decision Tree - TEST")
#print(metrics.classification_report(
   # y_test,
    #y_pred_d_tree_test,
   # digits=4
#))

#svm
#y_pred_svm_test = svm.predict(x_test)

# Évaluation sur les vraies classes du test
#print("svm - TEST")
#print(metrics.classification_report(
   # y_test,
    #y_pred_svm_test,
    #digits=4
#))

#Random Forest
#y_pred_rf_test = rf.predict(x_test)

# Évaluation sur les vraies classes du test
#print("Random Forest - TEST")
#print(metrics.classification_report(
   # y_test,
    #y_pred_rf_test,
   # digits=4
#))