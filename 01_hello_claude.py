# 01_hello_claude.py
# Premier appel à l'API Claude pour vérifier que tout fonctionne

import os
from dotenv import load_dotenv
from anthropic import Anthropic

# Charge les variables du fichier .env (notamment ta clé API)
load_dotenv()

# Crée le client Anthropic (lit automatiquement ANTHROPIC_API_KEY depuis l'environnement)
client = Anthropic()

# Envoie un message à Claude
message = client.messages.create(
    model="claude-haiku-4-5-20251001",  # Modèle rapide et pas cher, parfait pour apprendre
    max_tokens=1024,                     # Limite de longueur de la réponse
    messages=[
        {
            "role": "user",
            "content": "Salut Claude ! Présente-toi en 2 phrases en français."
        }
    ]
)

# Affiche la réponse
print("Réponse de Claude :")
print(message.content[0].text)