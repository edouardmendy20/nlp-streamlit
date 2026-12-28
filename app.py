import json
import pickle
import re

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="NLP : sentiments et auto-complétion", page_icon="💬", layout="centered")

MODELS_DIR = "models"


# ----------------------------------------------------------------------------
# Chargement des modèles (mis en cache : chargés une seule fois)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle...")
def charger(prefixe_modele, fichier_tokenizer, fichier_config):
    modele = load_model(f"{MODELS_DIR}/{prefixe_modele}", compile=False)
    with open(f"{MODELS_DIR}/{fichier_tokenizer}", "rb") as f:
        tokenizer = pickle.load(f)
    with open(f"{MODELS_DIR}/{fichier_config}") as f:
        config = json.load(f)
    return modele, tokenizer, config


# ----------------------------------------------------------------------------
# Analyse de sentiments (même prétraitement que dans le notebook)
# ----------------------------------------------------------------------------
def restaurer_apostrophes(texte):
    return re.sub(r"\b(qu|[ldnjmtsc])\s+(?=\w)", r"\1'", texte)


def nettoyer(texte):
    texte = str(texte).lower()
    texte = texte.replace("’", "'").replace("`", "'")
    texte = re.sub(r"http\S+|www\.\S+", " ", texte)
    texte = re.sub(r"@\w+", " ", texte)
    texte = re.sub(r"#", " ", texte)
    texte = re.sub(r"&\w+;", " ", texte)
    texte = re.sub(r"&\s*(amp|lt|gt|quot)\s*;?", " ", texte)
    texte = re.sub(r"\bamp;", " ", texte)
    texte = re.sub(r"[^a-zàâäçéèêëîïôöùûüÿœæ' ]", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte


def page_sentiments():
    st.header("Analyse de sentiments (français)")
    st.write("Saisissez un tweet en français : le modèle prédit s'il est **positif** ou **négatif**.")
    modele, tokenizer, config = charger("sentiment_model.keras", "tokenizer_sentiment.pkl", "config_sentiment.json")
    st.caption(f"Modèle utilisé : {config.get('best_model', '?')}")

    exemples = [
        "Je suis vraiment content de ma journée !",
        "Je n'arrive jamais à dormir, c'est horrible",
        "Ce service est nul, je ne reviendrai plus",
        "Aucun argument n'est nécessaire, il y en a un pour vous",
    ]
    choix = st.selectbox("Exemples", [""] + exemples)
    texte = st.text_area("Tweet", value=choix, height=100, placeholder="Écrivez un tweet en français...")

    if st.button("Analyser", type="primary"):
        if not texte.strip():
            st.warning("Veuillez saisir un texte.")
            return
        propre = restaurer_apostrophes(nettoyer(texte))
        seq = tokenizer.texts_to_sequences([propre])
        if not seq[0]:
            st.warning("Aucun mot connu du modèle dans ce texte.")
            return
        x = pad_sequences(seq, maxlen=int(config["maxlen"]))
        proba_pos = float(modele.predict(x, verbose=0)[0][0])
        proba_neg = 1 - proba_pos
        if proba_pos >= 0.5:
            st.success(f"Sentiment : POSITIF ({proba_pos:.1%})")
        else:
            st.error(f"Sentiment : NÉGATIF ({proba_neg:.1%})")
        st.progress(proba_pos, text=f"Positif {proba_pos:.1%}  |  Négatif {proba_neg:.1%}")
        with st.expander("Texte après nettoyage"):
            st.code(propre)


# ----------------------------------------------------------------------------
# Auto-complétion (français et wolof)
# ----------------------------------------------------------------------------
def probabilites(texte, modele, tokenizer, maxlen):
    seq = tokenizer.texts_to_sequences([texte])[0]
    seq = pad_sequences([seq], maxlen=maxlen, padding="pre")
    probas = modele.predict(seq, verbose=0)[0].copy()
    probas[0] = 0  # l'indice 0 est réservé au padding
    return probas


def page_autocompletion(langue, nom, fichiers, exemples):
    st.header(f"Auto-complétion en {nom}")
    st.write("Saisissez le début d'une phrase : le modèle propose les mots suivants les plus probables et peut compléter la phrase.")
    modele, tokenizer, config = charger(*fichiers)
    maxlen = int(config["maxlen"])
    st.caption(f"Modèle utilisé : {config.get('best_model', '?')}")

    choix = st.selectbox("Exemples", [""] + exemples, key=f"ex_{langue}")
    texte = st.text_input("Début de la phrase", value=choix, key=f"txt_{langue}")
    nb_mots = st.slider("Nombre de mots à générer", 1, 30, 10, key=f"nb_{langue}")

    if not texte.strip():
        return

    probas = probabilites(texte, modele, tokenizer, maxlen)
    meilleurs = np.argsort(probas)[::-1][:5]
    st.subheader("Mots suivants les plus probables")
    for i in meilleurs:
        mot = tokenizer.index_word.get(int(i), "?")
        st.progress(min(float(probas[i]), 1.0), text=f"{mot}  ({probas[i]:.1%})")

    if st.button("Compléter la phrase", type="primary", key=f"btn_{langue}"):
        resultat = texte
        for _ in range(nb_mots):
            p = probabilites(resultat, modele, tokenizer, maxlen)
            mot = tokenizer.index_word.get(int(np.argmax(p)))
            if mot is None:
                break
            resultat += " " + mot
        st.success(resultat)


# ----------------------------------------------------------------------------
# Navigation
# ----------------------------------------------------------------------------
st.title("💬 NLP : sentiments et auto-complétion")
page = st.sidebar.radio(
    "Fonctionnalité",
    ["Analyse de sentiments (français)", "Auto-complétion (français)", "Auto-complétion (wolof)"],
)
st.sidebar.markdown("Projet Deep Learning : réseaux récurrents (SimpleRNN, LSTM, GRU et versions bidirectionnelles).")

if page.startswith("Analyse"):
    page_sentiments()
elif "français" in page:
    page_autocompletion(
        "fr", "français",
        ("autocomplete_fr.keras", "tokenizer_autocomplete_fr.pkl", "config_autocomplete_fr.json"),
        ["je suis à la", "il y a", "quel âge"],
    )
else:
    page_autocompletion(
        "wo", "wolof",
        ("autocomplete_wo.keras", "tokenizer_autocomplete_wo.pkl", "config_autocomplete_wo.json"),
        ["ñaata at", "naka nga", "ma ngi"],
    )
