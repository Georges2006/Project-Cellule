#COMPOSANT 1 : ANALYSE EXPLORATOIRE DES DONNEES (EDA)

 #- La taille du dataset, les dimensions des images, les formats de fichiers et les canaux de couleur.
#- Le nombre de classes et le nombre d’échantillons par classe.
#- Le déséquilibre entre les classes et la présence d’images manquantes, corrompues ou dupliquées.
#- Des images représentatives de chaque classe.
#- La variabilité à l’intérieur de chaque classe et entre les différentes classes.
#- Les sources potentielles de biais ou de difficultés.
#- L’adéquation du dataset aux tâches de classification et de génération d’images.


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

info = INFO["pathmnist"]
print("Nombre de classe:" , len(info["label"])) #Nombre de classes
print("classes:" , info["label"])
train_data = PathMNIST(split ="train" , size = 64 ,  download = True)
validation_data = PathMNIST(split  = "val" ,  size = 64 ,  download = True)
test_data = PathMNIST(split = "test" , size = 64 , download = True)

print("Nombre d'images pour le training :"  , len(train_data))
print("Nombre d'images de validation :", len(validation_data))
print("Nombrs d'images de test :" ,  len(test_data))
print( "Dimensions de chaque image:" , train_data.imgs.shape[1:])

print("Nombres d'échantillon par classe dans train ")
for i in range(9):
    count = np.sum(train_data.labels == i)
    print(f"{info['label'][str(i)]} : {count} images")
    
print("Nombres d'échantillon par classe dans validation")
for i in range(9):
    count = np.sum(validation_data.labels == i)
    print(f"{info['label'][str(i)]} : {count} images")
    
print("Nombres d'échantillon par classe dans test ")
for i in range(9):
    count = np.sum(test_data.labels == i)
    print(f"{info['label'][str(i)]} : {count} images")

#Equilibre des classes
print("Equilibre dans train")
for i in range(9):
    count = np.sum(train_data.labels==i)
    pourcentage =(count/len(train_data)*100)
    print(f"{info['label'][str(i)]} : {pourcentage:.2f}%")

print("Equilibre dans validation")
for i in range(9):
    count = np.sum(validation_data.labels==i)
    pourcentage =(count/len(train_data)*100)
    print(f"{info['label'][str(i)]} : {pourcentage:.2f}%")

print("Equilibre dans test")
for i in range(9):
    count = np.sum(test_data.labels==i)
    pourcentage =(count/len(train_data)*100)
    print(f"{info['label'][str(i)]} : {pourcentage:.2f}%")

#Image représentative  de chaque classe
# Créer une figure 3x3
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
axes = axes.flatten()

for i in range(9):
    # Trouver le premier indice de la classe i
    idx = np.where(train_data.labels.flatten() == i)[0][0]
    
    # Récupérer l'image
    image = train_data.imgs[idx]
    
    # Afficher l'image
    axes[i].imshow(image)
    axes[i].set_title(info["label"][str(i)])
    axes[i].axis("off")

#Images quelconque

indices = np.where(train_data.labels.flatten() == 2)[0]

# Sélectionner 5 images aléatoires différentes
rng = np.random.default_rng(42)
indices_choisis = rng.choice(indices, size=5, replace=False)

# Afficher les 5 images côte à côte
fig, axes = plt.subplots(1, 5, figsize=(15, 3))

for i, idx in enumerate(indices_choisis):
    axes[i].imshow(train_data.imgs[idx])
    axes[i].set_title(f"Lymphocyte {i+1}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()