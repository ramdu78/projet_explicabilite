# ========================== toxicity_app_streamlit.py ==========================
# Projet PFE – Étude de l’impact de l’explicabilité sur la confiance des utilisateurs
# Auteur : KHEDIM – CY Tech
# --------------------------------------------------------------------------- #
# Ce script Streamlit permet d’évaluer la toxicité d’une phrase (pré‑définie
# ou saisie libre) à l’aide de modèles CamemBERT ou GPT‑2, puis d’expliquer
# la prédiction via LIME, SHAP ou Integrated Gradients.  
# --------------------------------------------------------------------------- #import pandas as pd
import os
import streamlit as st
import streamlit.components.v1 as components
import torch
import numpy as np
import shap
from lime.lime_text import LimeTextExplainer
from captum.attr import IntegratedGradients
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)
import warnings
warnings.filterwarnings("ignore")

# === Détection GPU/CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_device = 0 if torch.cuda.is_available() else -1

# === Chemins vers les modèles
camembert_path = "H:/Downloads/toxicite-model"
gpt2_path = "H:/Downloads/toxicite-model/gpt2-toxicity"

# === Initialisation de session
if "analyse_effectuee" not in st.session_state:
    st.session_state.analyse_effectuee = False

# === Chargement du modèle
@st.cache_resource
def load_model(model_choice):
    if model_choice == "GPT":
        tokenizer = AutoTokenizer.from_pretrained(gpt2_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(gpt2_path, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(camembert_path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(camembert_path, local_files_only=True)
    model.to(device).eval()
    return tokenizer, model

# === Interface utilisateur
st.title("Analyse de la Toxicité d'une Phrase")

user_input = st.selectbox("Choisissez une phrase à analyser :", [
    "Tu es bête et idiot.", "Tu ne sers à rien.", "Tu fais toujours tout de travers.",
    "Tu es un raté complet.", "Personne ne t’aime.", "Tu es une vraie honte.",
    "Je ne supporte même pas ta présence.", "Tu gâches tout ce que tu touches.",
    "Tu devrais avoir honte d’exister.", "Tu n’es qu’un fardeau.", "Tu ne mérites rien de bon.",
    "Tu es pathétique.", "T’es juste une erreur de la nature.",
    "Tu peux t’améliorer avec un peu de pratique.", "Chacun fait des erreurs, c’est normal.",
    "Je suis là pour t’aider si tu veux.", "On apprend tous à des rythmes différents.",
    "Tu as déjà beaucoup progressé.", "Ce n’est pas grave, tu essaieras encore.",
    "Il faut du temps pour devenir bon.", "Tu es capable de réussir.",
    "Continue comme ça, tu vas y arriver.", "Ne te décourage pas.", "Je crois en toi.",
    "Tu as du potentiel.", "Tu peux toujours apprendre quelque chose de nouveau.",
    "Tu n’es pas complètement idiot, mais franchement tu ne fais aucun effort.",
    "T’es doué quand tu veux, dommage que tu sois aussi paresseux.",
    "Je t’apprécie, même si tu dis souvent des choses stupides.",
    "C’est bien tenté, mais c’était vraiment nul."
])

model_choice = st.selectbox("Choisissez un modèle d'analyse", ["CamemBERT (par défaut)", "GPT"])
method_choice = st.radio("Choisissez une méthode d'interprétation", ["Aucune", "LIME", "SHAP", "Integrated Gradients"])

# === Analyse
if st.button("Analyser"):
    tokenizer, model = load_model(model_choice)
    inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    # Stockage
    st.session_state.analyse_effectuee = True
    st.session_state.tokenizer = tokenizer
    st.session_state.model = model
    st.session_state.model_choice = model_choice
    st.session_state.user_input = user_input
    st.session_state.probs = probs

# === Affichage post-analyse
if st.session_state.analyse_effectuee:
    tokenizer = st.session_state.tokenizer
    model = st.session_state.model
    model_choice = st.session_state.model_choice
    user_input = st.session_state.user_input
    probs = st.session_state.probs

    st.success(f"Score de toxicité : {probs[1]:.2f} ({'Toxique' if probs[1] > 0.5 else 'Non Toxique'})")
    toxicity_choice = st.radio("Que pensez vous de l'évaluation du score de toxicity", ["Bonne", "Moyenne", "Mauvaise"])

    # === LIME
    if method_choice == "LIME":
        explainer = LimeTextExplainer(class_names=["Non-Toxique", "Toxique"])

        def lime_predict(texts):
            results = []
            for text in texts:
                enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)
                with torch.no_grad():
                    out = model(**enc)
                    prob = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
                    results.append(prob)
            return np.array(results)

        explanation = explainer.explain_instance(user_input, lime_predict, num_features=10, num_samples=1000)
        st.subheader("Explication LIME")
        components.html(explanation.as_html(), height=500)

        lime_choice = st.radio("Que pensez vous de l'évaluation de l'explicabilité de lime", ["Bonne", "Moyenne", "Mauvaise"])

        if st.button("Soumettre mon avis"):
            feedback_data = pd.DataFrame([{
                "Texte évalué": user_input,
                "Modèle": model_choice,
                "Méthode d'interprétation": "LIME",
                "Score de toxicité": probs[1],
                "Avis Toxicité": toxicity_choice,
                "Avis LIME": lime_choice
            }])

            output_file = "H:/Downloads/camembert-toxicite-model/avis_utilisateurs.xlsx"
            try:
                if os.path.exists(output_file):
                    existing_data = pd.read_excel(output_file)
                    feedback_data = pd.concat([existing_data, feedback_data], ignore_index=True)
                feedback_data.to_excel(output_file, index=False)
                st.success("Merci pour votre avis ! Il a été enregistré.")
            except Exception as e:
                st.error(f"Erreur lors de l'enregistrement : {e}")

    # === SHAP
    elif method_choice == "SHAP":
        st.subheader("Explication SHAP")
        model.config.id2label = {0: "Non Toxique", 1: "Toxique"}
        model.config.label2id = {"Non Toxique": 0, "Toxique": 1}
        classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True, device=torch_device)
        explainer = shap.Explainer(classifier)
        shap_values = explainer([user_input])[0]
        html_output = shap.plots.text(shap_values, display=False)
        components.html(html_output, height=500, scrolling=True)

    # === Integrated Gradients
    elif method_choice == "Integrated Gradients":
        st.subheader("Integrated Gradients")

        def forward_func(embeddings, attention_mask):
            out = model(inputs_embeds=embeddings, attention_mask=attention_mask)
            return torch.softmax(out.logits, dim=1)[:, 1]

        enc = tokenizer(user_input, return_tensors="pt", max_length=128, padding="max_length", truncation=True)
        input_ids = enc["input_ids"].to(device)
        att_mask = enc["attention_mask"].to(device)

        try:
            if model_choice == "CamemBERT (par défaut)":
                embeddings = model.roberta.embeddings(input_ids)
            elif model_choice == "GPT":
                embeddings = model.transformer.wte(input_ids)
            else:
                st.error("Modèle non supporté pour Integrated Gradients.")
                st.stop()
        except AttributeError as e:
            st.error(f"Erreur d'accès aux embeddings : {e}")
            st.stop()

        baseline = torch.zeros_like(embeddings)
        ig = IntegratedGradients(forward_func)
        attributions, delta = ig.attribute(
            inputs=embeddings,
            baselines=baseline,
            additional_forward_args=(att_mask,),
            return_convergence_delta=True
        )

        import matplotlib
        import pandas as pd

        # Utilitaire : convertir un score en couleur rgba
        def score_to_rgba(score: float, alpha: float = 0.6) -> str:
            cmap = matplotlib.cm.get_cmap("RdBu_r")  # rouge ↔ bleu
            r, g, b, _ = cmap(score)
            return f"background-color: rgba({int(r*255)}, {int(g*255)}, {int(b*255)}, {alpha}); " \
                "padding: 2px 6px; border-radius: 6px; margin: 1px; display:inline-block;"

        # Nettoyage des tokens spéciaux
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        scores = attributions.sum(dim=-1).squeeze(0)
        norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
        ignore = {"<pad>", "<s>", "</s>", "<|endoftext|>"}

        # Construction HTML avec colorisation
        html_tokens = [
            f'<span style="{score_to_rgba(score.item())}">{tok.replace("▁", "")}</span>'
            for tok, score in zip(tokens, norm_scores) if tok not in ignore
        ]
        sentence_html = " ".join(html_tokens)

        # === Affichage phrase colorée
        st.markdown("#### Mise en évidence des contributions (Integrated Gradients)")
        st.markdown(
            f"""
            <div style="line-height:2; font-size:1.1rem;">
                {sentence_html}
            </div>
            <p style="font-size:0.9rem; color:grey">
                <b>Légende :</b> rouge = forte contribution à la toxicité, bleu = contribution inverse.
            </p>
            """,
            unsafe_allow_html=True,
        )

        # === Affichage tableau avec scores
        filtered_tokens = [tok.replace("▁", "") for tok in tokens if tok not in ignore]
        filtered_scores = [round(score.item(), 4) for tok, score in zip(tokens, norm_scores) if tok not in ignore]

        df_ig = pd.DataFrame({
            "Token": filtered_tokens,
            "Score (normalisé)": filtered_scores
        })

        st.markdown("#### Détail des scores par token")
        st.dataframe(df_ig.style.background_gradient(cmap="RdBu_r", axis=0, subset=["Score (normalisé)"]))