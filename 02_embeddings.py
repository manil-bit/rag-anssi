# 02_embeddings.py
# Comprendre les embeddings : comment l'IA mesure le sens des textes

from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Charger le modèle d'embeddings (téléchargement la 1ère fois, environ 100-200 Mo)
# Ce modèle est multilingue (français, anglais, etc.) et tourne 100% en local, gratuit
print("Chargement du modèle d'embeddings... (peut prendre 30-60s la première fois)")
modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("Modèle chargé !\n")

# 2. Nos phrases de test
phrases = [
    "Mon chien aime jouer dans le jardin",
    "Mon labrador adore courir dehors",
    "La bourse de Paris a chuté de 3%",
    "Les marchés financiers sont en baisse",
    "J'ai mangé une délicieuse pizza"
]

# 3. Calculer les embeddings (vecteurs) de chaque phrase
print("Calcul des embeddings...")
vecteurs = modele.encode(phrases)
print(f"Chaque phrase est devenue un vecteur de {vecteurs.shape[1]} nombres.\n")

# 4. Afficher les 10 premiers nombres du premier vecteur (juste pour voir à quoi ça ressemble)
print("Aperçu du vecteur de la phrase 1 (10 premières dimensions sur 384) :")
print(vecteurs[0][:10])
print("...\n")

# 5. Fonction pour calculer la similarité cosinus entre 2 vecteurs
# Retourne un score entre -1 (opposés) et 1 (identiques)
def similarite(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

# 6. Comparer toutes les phrases entre elles
print("=" * 70)
print("SIMILARITÉ ENTRE LES PHRASES (1.0 = identique, 0 = sans rapport)")
print("=" * 70)

for i in range(len(phrases)):
    for j in range(i + 1, len(phrases)):
        score = similarite(vecteurs[i], vecteurs[j])
        # On formate joliment l'affichage
        print(f"\nPhrase {i+1} : « {phrases[i]} »")
        print(f"Phrase {j+1} : « {phrases[j]} »")
        print(f"→ Similarité : {score:.3f}")