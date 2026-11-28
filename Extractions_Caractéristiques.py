
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F
import torchvision.transforms as T
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import datasets
from medmnist import PathMNIST
from medmnist import INFO
import skimage as ski
import skimage.io
import skimage.color
import skimage.filters
import skimage.measure
import skimage.morphology

from dataset import train_data , validation_data , test_data

# Extractions of caracteristics
import numpy as np
import pandas as pd
import skimage as ski

from skimage.feature import graycomatrix, graycoprops
from scipy.stats import entropy as scipy_entropy


#Feature	Description
#GLCM_Contrast	Mesure les différences d'intensité entre pixels voisins
#GLCM_Homogeneity	Mesure la similarité des intensités entre pixels voisins
#GLCM_Energy	Mesure la régularité des textures
#Mean_R	Moyenne des intensités du canal rouge
#Mean_G	Moyenne des intensités du canal vert
#Mean_B	Moyenne des intensités du canal bleu
#Std_R	Écart-type des intensités du canal rouge
#Std_G	Écart-type des intensités du canal vert
#Std_B	Écart-type des intensités du canal bleu
#Entropy	Mesure la diversité des intensités des pixels dans l'image                                      

# =====================================================
# 1. FONCTION D'EXTRACTION DES 10 CARACTÉRISTIQUES
# =====================================================

def extract_features(image):

    # Conversion en niveaux de gris
    gray = ski.color.rgb2gray(image)
    gray_uint8 = ski.util.img_as_ubyte(gray)

    # -------------------------------------------------
    # FEATURES DE COULEUR (RGB)
    # -------------------------------------------------

    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]

    mean_r, mean_g, mean_b = R.mean(), G.mean(), B.mean()
    std_r, std_g, std_b = R.std(), G.std(), B.std()

    # -------------------------------------------------
    # FEATURES DE TEXTURE (GLCM)
    # -------------------------------------------------

    # Construction de la matrice de cooccurrence
    glcm = graycomatrix(
        gray_uint8,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    # Calcul des descripteurs GLCM
    glcm_contrast = graycoprops(glcm, "contrast")[0, 0]
    glcm_homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    glcm_energy = graycoprops(glcm, "energy")[0, 0]

    # -------------------------------------------------
    # ENTROPIE
    # -------------------------------------------------

    hist, _ = np.histogram(
        gray_uint8,
        bins=256,
        range=(0, 256)
    )

    hist_norm = hist / hist.sum()
    pixel_entropy = scipy_entropy(hist_norm)

    # -------------------------------------------------
    # RETOURNER LES 10 CARACTÉRISTIQUES
    # -------------------------------------------------

    return {
        "Mean_R": mean_r,
        "Mean_G": mean_g,
        "Mean_B": mean_b,
        "Std_R": std_r,
        "Std_G": std_g,
        "Std_B": std_b,
        "GLCM_Contrast": glcm_contrast,
        "GLCM_Homogeneity": glcm_homogeneity,
        "GLCM_Energy": glcm_energy,
        "Entropy": pixel_entropy
    }


# =====================================================
# 2. EXTRACTION DES CARACTÉRISTIQUES D'UN DATASET
# =====================================================

def extract_dataset_features(dataset):

    results = []

    for i, image in enumerate(dataset.imgs):

        # Extraction des caractéristiques
        feats = extract_features(image)

        # Ajouter le label de l'image
        feats["Label"] = int(dataset.labels[i].item())

        results.append(feats)

        # Affichage de la progression
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(dataset)} images traitées")

    # Conversion en DataFrame
    df = pd.DataFrame(results)

    return df


# =====================================================
# 3. EXTRACTION POUR TRAIN, VALIDATION ET TEST
# =====================================================

print("Extraction des caractéristiques TRAIN")
df_train = extract_dataset_features(train_data)

print("\nExtraction des caractéristiques VALIDATION...")
df_validation = extract_dataset_features(validation_data)

print("\nExtraction des caractéristiques TEST...")
df_test = extract_dataset_features(test_data)


# =====================================================
# 4. AFFICHAGE DES DIMENSIONS
# =====================================================

print("\nDimensions des DataFrames :")

print("Train :", df_train.shape)
print("Validation :", df_validation.shape)
print("Test :", df_test.shape)

print("\nAperçu des caractéristiques :")
print(df_train.head())


# =====================================================
# 5. SAUVEGARDE DES CARACTÉRISTIQUES EN CSV
# =====================================================

df_train.to_csv("features_train.csv", index=False)
df_validation.to_csv("features_validation.csv", index=False)
df_test.to_csv("features_test.csv", index=False)

print("\nFichiers CSV sauvegardés avec succès !")

#Label	Class name
#0	adipose
#1	background
#2	debris
#3	lymphocytes
#4	mucus
#5	smooth muscle
#6	normal colon mucosa
#7	cancer-associated stroma
#8	colorectal adenocarcinoma epithelium



