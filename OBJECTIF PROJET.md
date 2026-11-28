. OBJECTIF DU PROJET
L’objectif est de concevoir, développer et évaluer un assistant intelligent combinant quatre composants d’intelligence artificielle :
1. Un classificateur traditionnel de Machine Learning.
2. Un classificateur de Deep Learning (apprentissage profond).
3. Un modèle d’IA générative pour la génération d’images.
4. Un grand modèle de langage (LLM) amélioré par la génération augmentée par récupération (RAG).
Les quatre composants doivent être intégrés à l’aide de LangChain et accessibles via une application Gradio fonctionnelle.

L’assistant doit pouvoir accepter des entrées textuelles et/ou des images, sélectionner les outils appropriés et fournir des résultats utiles, tels que des prédictions de classes, des images générées et des réponses fondées sur des documents pertinents.

Le projet ne consiste pas simplement à implémenter quatre modèles indépendants. L’objectif principal est de démontrer comment ils peuvent fonctionner ensemble au sein d’une application cohérente.

COMPOSANT 1 : ANALYSE EXPLORATOIRE DES DONNÉES (EDA)
Les équipes doivent effectuer une analyse exploratoire des données (EDA) avant d’entraîner leurs modèles.

L’analyse doit couvrir, lorsque cela est pertinent :
- La taille du dataset, les dimensions des images, les formats de fichiers et les canaux de couleur.
- Le nombre de classes et le nombre d’échantillons par classe.
- Le déséquilibre entre les classes et la présence d’images manquantes, corrompues ou dupliquées.
- Des images représentatives de chaque classe.
- La variabilité à l’intérieur de chaque classe et entre les différentes classes.
- Les sources potentielles de biais ou de difficultés.
- L’adéquation du dataset aux tâches de classification et de génération d’images.
Les équipes doivent expliquer comment l’EDA a influencé leurs choix concernant le prétraitement, l’extraction et la construction des caractéristiques (feature engineering), la sélection des modèles et la stratégie d’évaluation.
4. COMPOSANT 2 : MODÈLE DE RÉFÉRENCE EN MACHINE LEARNING TRADITIONNEL
Les équipes doivent développer un classificateur de Machine Learning traditionnel afin d’établir un modèle de référence (baseline).

L’implémentation doit inclure :
- Un prétraitement et une extraction de caractéristiques appropriés.
- La construction de caractéristiques (feature engineering), si nécessaire.
- Le choix d’un algorithme de Machine Learning traditionnel adapté.
- L’entraînement et la validation.
- Une évaluation utilisant l’accuracy (exactitude), la précision, le rappel (recall) et le score F1.
Les approches possibles comprennent :
- Les caractéristiques HOG combinées à un SVM.
- Les descripteurs de couleur ou de texture combinés à une forêt aléatoire (Random Forest).
- Toute autre méthode de classification basée sur des caractéristiques, à condition qu’elle soit justifiée.
Pour la classification multiclasse, les équipes doivent préciser la méthode de calcul de la moyenne utilisée pour la précision, le rappel et le score F1.

Les scores calculés avec une moyenne macro (macro-average) sont recommandés lorsque le déséquilibre entre les classes constitue un problème.

Les résultats doivent inclure une matrice de confusion, ainsi qu’une explication des points forts et des limites du modèle de référence.
5. COMPOSANT 3 : CLASSIFICATEUR DE DEEP LEARNING
Les équipes doivent sélectionner et implémenter un classificateur de Deep Learning destiné à améliorer les performances du modèle traditionnel.

Les approches possibles comprennent :
- Un réseau de neurones convolutif (CNN) entraîné à partir de zéro.
- Un modèle de vision préentraîné, adapté au dataset sélectionné par fine-tuning.
L’équipe doit :
- Expliquer et justifier l’architecture choisie.
- Décrire le prétraitement et les éventuelles techniques d’augmentation des données appliquées pendant l’entraînement.
- Définir le protocole d’entraînement, de validation et de test.
- Optimiser systématiquement les hyperparamètres.
- Présenter l’accuracy, la précision, le rappel et le score F1.
- Comparer les résultats finaux avec ceux du modèle traditionnel.
- Analyser les erreurs, les limites et l’impact des choix de conception.
Les hyperparamètres peuvent inclure :
- Le taux d’apprentissage (learning rate).
- La taille des lots (batch size).
- L’optimiseur.
- La régularisation par décroissance des poids (weight decay).
- Le dropout.
- La profondeur de l’architecture.
- Le nombre d’époques d’entraînement (epochs).
- La stratégie de fine-tuning.
Le rapport doit expliquer pourquoi les hyperparamètres sélectionnés et la configuration finale sont appropriés, en s’appuyant sur les résultats de validation ou sur des expériences contrôlées.

Les hyperparamètres ne doivent pas être choisis à partir du jeu de test.

Les deux classificateurs doivent être évalués sur le même jeu de test réel, mis de côté pendant l’entraînement, afin de garantir une comparaison équitable.
6. COMPOSANT 4 : IA GÉNÉRATIVE POUR LA GÉNÉRATION D’IMAGES
Les équipes doivent développer un modèle de génération d’images capable de produire des images correspondant aux classes du dataset choisi.

Selon le modèle utilisé, les utilisateurs doivent pouvoir :
- Générer une image à partir d’un prompt textuel décrivant une classe ou des caractéristiques visuelles souhaitées.
- Générer une image conditionnée par une image de référence, lorsque le modèle le permet.
- Visualiser l’image générée et le prompt utilisé.
- Soumettre l’image générée au classificateur traditionnel et/ou au classificateur de Deep Learning.
- Observer et analyser la classe prédite et les scores de confiance, lorsqu’ils sont disponibles.
Les équipes peuvent entraîner un modèle génératif à partir de zéro, utiliser un modèle génératif préentraîné ou effectuer un fine-tuning d’un modèle approprié lorsque cela est réalisable.

Elles doivent documenter le modèle utilisé, ses besoins pour l’inférence, ses limites ainsi que tout service externe ou API employé.

Les modèles possibles comprennent :
- Les autoencodeurs variationnels (VAE).
- Les réseaux antagonistes génératifs (GAN).
- Les modèles de diffusion (Diffusion Models).
L’objectif n’est pas d’augmenter le dataset d’entraînement du classificateur à l’aide de données synthétiques.

Il s’agit plutôt d’étudier si le modèle génératif peut créer des images plausibles correspondant aux classes du dataset et si le classificateur entraîné est capable de les reconnaître correctement.

L’évaluation doit inclure :
- Des exemples représentatifs d’images générées pour les différentes classes.
- Les prompts utilisés.
- Les prédictions obtenues.
- Une analyse des cas d’échec.
Lorsque cela est possible, les équipes doivent indiquer la proportion d’images générées qui ont été classées dans la classe attendue.

Elles doivent distinguer deux aspects :
1. La capacité du modèle génératif à produire une image visuellement plausible.
2. La capacité du classificateur à prédire la classe souhaitée.
Une prédiction correcte du classificateur ne prouve pas, à elle seule, que l’image générée est réaliste ou sémantiquement correcte.

Les équipes doivent s’assurer que les images générées sont compatibles avec le format d’entrée, les dimensions et le pipeline de prétraitement attendus par le classificateur.
7. COMPOSANT 5 : LLM AVEC GÉNÉRATION AUGMENTÉE PAR RÉCUPÉRATION (RAG)
Les équipes doivent sélectionner un LLM de base et implémenter un pipeline RAG afin de répondre à des questions concernant le dataset, ses classes et les connaissances pertinentes du domaine.

L’implémentation doit être réalisée localement à l’aide d’Ollama.

La base de connaissances doit contenir des ressources textuelles fiables en rapport avec le domaine sélectionné.

Par exemple :
- Des fiches descriptives sur les maladies des plantes pour un dataset d’images végétales.
- De la documentation sur les panneaux de signalisation pour un dataset de panneaux routiers.
- Des documents sur l’occupation des sols pour des images satellites.
- Des références sur les vêtements et les textiles pour un dataset de mode.
- Des descriptions alimentaires ou des documents de référence pour un dataset d’images de nourriture.
- Des guides de caractères pour un dataset de caractères manuscrits.
Le dataset d’images peut ne contenir que des images et leurs étiquettes.

Les équipes sont responsables de la collecte ou de la préparation des documents appropriés, de la documentation de leurs sources et de la vérification que la base de connaissances permet de répondre aux questions prévues.

L’implémentation RAG doit comprendre :
- La collecte et la préparation des documents.
- Le découpage des documents en segments (chunking) et la génération d’embeddings.
- Une base de données vectorielle telle que Chroma ou FAISS.
- La récupération des passages pertinents.
- La génération de réponses à l’aide du LLM.
- Des réponses fondées sur les sources, ainsi qu’une gestion appropriée des cas où les preuves sont insuffisantes.
L’assistant doit pouvoir répondre à des questions telles que :
- Que signifie cette étiquette de classe ?
- Quelles caractéristiques distinguent cette classe des classes similaires ?
- Quelles connaissances du domaine sont pertinentes pour cette image ?
- Pourquoi le classificateur pourrait-il confondre deux classes ?
- Quelles informations de la base de connaissances justifient la réponse ?
L’équipe doit évaluer un ensemble de questions représentatives et documenter :
- L’exactitude des réponses.
- La qualité de la récupération des informations.
- Les affirmations non étayées par les sources.
- Les limites du système.
Le LLM ne doit pas être considéré comme capable d’identifier une image téléchargée uniquement à partir de documents textuels.

La classification des images doit être réalisée par le classificateur approprié, tandis que le LLM et le composant RAG apportent des connaissances textuelles complémentaires.
8. INTÉGRATION AVEC LANGCHAIN ET COMPORTEMENT DE L’AGENT
LangChain doit être utilisé pour intégrer les quatre composants dans une seule application.

Les équipes doivent rendre leurs composants accessibles à travers des outils ou des fonctions appelables.

La couche d’orchestration doit interpréter la demande de l’utilisateur et appeler le composant approprié ou une séquence de composants.

Par exemple :
- Une demande de classification d’image doit appeler les classificateurs traditionnel et Deep Learning, puis comparer leurs prédictions.
- Une demande de génération d’image doit appeler le modèle génératif et, éventuellement, soumettre l’image générée aux classificateurs.
- Une question concernant la classe prédite d’une image doit utiliser la sortie du classificateur et, si nécessaire, récupérer des connaissances complémentaires grâce au RAG.
- Une demande d’explication textuelle doit utiliser le LLM et les documents pertinents récupérés.
Les équipes doivent expliquer :
- Le fonctionnement de l’orchestration.
- Les critères déterminant la sélection des outils.
- La manière dont les erreurs des outils sont gérées.
- Comment l’application évite de présenter des conclusions non justifiées.
Un système multi-agents entièrement autonome n’est pas obligatoire.

Un workflow bien conçu reposant sur l’appel d’outils (tool calling) est suffisant, à condition que ses décisions et ses intégrations soient claires.
9. APPLICATION GRADIO ET EXPÉRIENCE UTILISATEUR
Gradio doit fournir l’interface finale destinée aux utilisateurs.

L’application doit prendre en charge les interactions uniquement textuelles et/ou combinant texte et image, selon le workflow choisi.

Au minimum, les trois scénarios suivants doivent être démontrés.
Scénario A — Classification
L’utilisateur télécharge une image et demande sa classification.

L’application affiche :
- La prédiction du modèle traditionnel.
- La prédiction du modèle de Deep Learning.
- Les résultats d’évaluation permettant de contextualiser les performances relatives des deux modèles.
Scénario B — Génération et classification d’images
L’utilisateur fournit un prompt textuel ou une image de référence, lorsque cette fonctionnalité est prise en charge.

Le modèle génératif crée une image, puis le classificateur entraîné prédit sa classe.

L’application affiche :
- Le prompt utilisé.
- L’image générée.
- La prédiction obtenue.
Scénario C — Questions-réponses sur une image et son domaine
L’utilisateur pose une question concernant une image ou sa classe prédite.

L’application utilise la sortie du classificateur et récupère des documents pertinents grâce au RAG afin de produire une réponse fondée sur des sources.

Les équipes peuvent ajouter d’autres fonctionnalités, mais l’interface doit démontrer une véritable intégration des composants, et non simplement présenter des démonstrations indépendantes de modèles déconnectés.
10. PRÉPARATION DU DATASET ET REPRODUCTIBILITÉ
Les équipes doivent choisir un dataset pouvant être traité avec les ressources informatiques disponibles pour les étudiants.

Le protocole de préparation du dataset doit documenter :
- La source du dataset, sa licence et les étiquettes des classes.
- La répartition entre les ensembles d’entraînement, de validation et de test.
- Les graines aléatoires (random seeds) et le prétraitement.
- Le redimensionnement et la normalisation des images.
- La construction des caractéristiques pour le modèle traditionnel.
- Les configurations des modèles et les versions des dépendances.
- La procédure permettant de reproduire les principales expériences.
Tous les classificateurs doivent être entraînés et évalués selon un protocole clairement documenté.

Le jeu de test réel doit rester séparé de l’entraînement et de l’optimisation des hyperparamètres.

Les équipes doivent privilégier, lorsque cela est approprié, des sous-ensembles de données de taille raisonnable, particulièrement lorsque les ressources de calcul sont limitées.

Toute stratégie d’échantillonnage doit être documentée et conserver suffisamment d’exemples par classe pour permettre une évaluation significative.

Remarque : le document original contient ici une phrase incomplète (« The following are t »), qui ne peut pas être traduite intégralement.
11. SÉLECTION ET JUSTIFICATION DES MODÈLES
Les groupes sont libres de sélectionner les modèles qu’ils jugent appropriés.

Il n’est pas obligatoire que tous les groupes utilisent :
- Le même classificateur traditionnel.
- La même architecture de Deep Learning.
- Le même modèle de génération d’images.
- Le même LLM de base.
Cependant, chaque choix de modèle doit être justifié en fonction :
- Du dataset.
- De la tâche à réaliser.
- Des besoins en ressources de calcul.
- Des performances attendues.
- Des preuves expérimentales.
Il ne suffit pas de simplement nommer un modèle ou d’affirmer qu’il est populaire.

Les équipes doivent expliquer les alternatives envisagées, les compromis associés et les éléments justifiant leurs choix finaux.
12. INTÉGRITÉ ACADÉMIQUE
L’utilisation d’outils d’intelligence artificielle pour réaliser les travaux évalués du projet est fortement déconseillée.

Les équipes dont il sera établi qu’elles se sont appuyées sur l’IA pour réaliser le projet à leur place seront pénalisées en conséquence.

Tous les membres de l’équipe doivent comprendre et être capables d’expliquer :
- Leurs contributions individuelles.
- Leur code.
- Leurs expériences.
- Les modèles utilisés.
- Les conclusions obtenues.
Les contributions individuelles importantes et les décisions d’implémentation doivent être traçables.

Cette restriction concerne l’utilisation d’outils d’IA pour effectuer à la place des étudiants le travail faisant l’objet de l’évaluation.

Elle n’interdit pas les composants d’IA générative et de LLM explicitement exigés dans le projet.

Tous les datasets, codes, modèles, bibliothèques et sources de connaissances externes doivent être correctement cités.
13. LIVRABLES FINAUX
Chaque équipe doit remettre les éléments suivants.
A. Rapport final — maximum 5 pages
Le rapport doit couvrir l’ensemble du projet, notamment :
- La définition du problème et la présentation du dataset.
- L’analyse exploratoire des données (EDA) et le prétraitement.
- Le feature engineering et le modèle traditionnel de référence.
- Le modèle de Deep Learning et l’optimisation des hyperparamètres.
- Le modèle génératif, les prompts et l’évaluation des images générées.
- Le LLM, la base de connaissances RAG et son évaluation.
- L’intégration avec LangChain et l’application Gradio.
- Les résultats, les limites et les conclusions.
- Une répartition claire des contributions individuelles de chaque membre de l’équipe.
La limite de cinq pages s’applique uniquement au rapport. Des annexes ou des fichiers complémentaires supplémentaires sont autorisés.
B. Présentation PowerPoint
La présentation doit résumer :
- Le problème étudié.
- Le dataset.
- La méthodologie.
- Les choix des modèles.
- Les expériences.
- Les résultats.
- Les conclusions.
Elle doit expliquer comment les quatre composants sont intégrés et présenter les preuves les plus importantes justifiant les décisions de l’équipe.
C. Application Gradio fonctionnelle et démonstration
L’application doit fonctionner et démontrer les workflows exigés.

Les équipes doivent être prêtes à expliquer leur implémentation et à répondre aux questions concernant les résultats.
14. PRÉSENTATION FINALE
Chaque équipe dispose de 15 minutes au total, comprenant la présentation PowerPoint et la démonstration en direct de l’application Gradio.

La démonstration doit inclure, dans la mesure où le temps le permet :
- La classification d’images.
- La classification d’images générées.
- Les questions-réponses basées sur le RAG.
Les équipes doivent répéter l’ensemble du déroulement et préparer une solution de secours en cas d’indisponibilité d’une API distante ou d’une connexion réseau.

Chaque membre de l’équipe doit être prêt à expliquer sa contribution individuelle.