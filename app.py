import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import streamlit as st
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Building AI Agents with CrewAI | E-Commerce Analytics",
    page_icon="🤖",
    layout="wide",
)

REPO_ID = "Anl08By/Building_AI_Agents_with_CrewAI_Project"
HF_SUBFOLDER = "saved_models_crewai"


def safe_joblib_load(filepath):
    try:
        return joblib.load(filepath)
    except Exception:
        import joblib.numpy_pickle as jnp
        import sklearn.tree._tree as _stree

        OrigTree = _stree.Tree
        orig_find_class = jnp.NumpyUnpickler.find_class

        def patched_find_class(self, module, name):
            if module == "sklearn.tree._tree" and name == "Tree":
                class TreeAdapter:
                    def __new__(cls, *args):
                        if len(args) == 3:
                            try:
                                return OrigTree(*args, 1)
                            except TypeError:
                                return OrigTree(*args)
                        if len(args) == 4:
                            try:
                                return OrigTree(*args)
                            except TypeError:
                                return OrigTree(*args[:3])
                        return OrigTree(*args)

                return TreeAdapter
            return orig_find_class(self, module, name)

        jnp.NumpyUnpickler.find_class = patched_find_class
        try:
            return joblib.load(filepath)
        finally:
            jnp.NumpyUnpickler.find_class = orig_find_class


def load_keras_or_numpy_model(filepath):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(filepath)
    except Exception:
        import json
        import tempfile
        import zipfile
        import h5py

        class NumpySequentialModel:
            def __init__(self, layers_weights):
                self.layers_weights = layers_weights

            def predict(self, x_arr, verbose=0):
                out = np.asarray(x_arr, dtype=np.float32)
                for kernel, bias, activation in self.layers_weights:
                    out = out @ kernel + bias
                    if activation == "relu":
                        out = np.maximum(0.0, out)
                    elif activation == "sigmoid":
                        out = 1.0 / (1.0 + np.exp(-np.clip(out, -50.0, 50.0)))
                return out

        with zipfile.ZipFile(filepath, "r") as zf:
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = tmp.name

        extracted = []
        try:
            with h5py.File(tmp_path, "r") as hf:
                layers_grp = hf.get("layers", hf)
                dense_configs = [
                    ly["config"]
                    for ly in cfg.get("config", {}).get("layers", [])
                    if ly.get("class_name") == "Dense"
                ]
                avail_keys = sorted(list(layers_grp.keys()))
                for idx, d_cfg in enumerate(dense_configs):
                    lname = d_cfg.get("name", "")
                    act = d_cfg.get("activation", "linear")
                    target_grp = None
                    if lname in layers_grp:
                        target_grp = layers_grp[lname]
                    else:
                        dense_keys = [k for k in avail_keys if "dense" in k.lower()]
                        if idx < len(dense_keys):
                            target_grp = layers_grp[dense_keys[idx]]
                    if target_grp is not None:
                        vars_grp = target_grp.get("vars", target_grp)
                        kernel = np.asarray(vars_grp["0"], dtype=np.float32)
                        bias = np.asarray(vars_grp["1"], dtype=np.float32)
                        extracted.append((kernel, bias, act))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return NumpySequentialModel(extracted)


@st.cache_resource
def load_artifacts():
    def fetch_file(filename):
        try:
            return hf_hub_download(
                repo_id=REPO_ID, subfolder=HF_SUBFOLDER, filename=filename
            )
        except Exception:
            return hf_hub_download(repo_id=REPO_ID, filename=filename)

    dt_model = safe_joblib_load(fetch_file("decision_tree_model.pkl"))
    lr_model = safe_joblib_load(fetch_file("logistic_regression_model.pkl"))
    nlp_pipeline = safe_joblib_load(fetch_file("nlp_behavior_pipeline.pkl"))
    ann_model = load_keras_or_numpy_model(fetch_file("ann_deep_learning_model.keras"))
    le = safe_joblib_load(fetch_file("label_encoder.pkl"))
    scaler_bundle = safe_joblib_load(fetch_file("standard_scaler.pkl"))
    summary_bundle = safe_joblib_load(fetch_file("analytics_summary.pkl"))

    try:
        crew_blueprint = safe_joblib_load(fetch_file("crew_blueprint.pkl"))
    except Exception:
        crew_blueprint = {
            "agents": [
                "E-Ticaret Veri Analisti",
                "Müşteri Sadakati Uzmanı",
                "E-Ticaret Büyüme Stratejisti",
            ],
            "llm": "Local / Deterministic Agent Engine",
        }

    try:
        latest_report = safe_joblib_load(fetch_file("latest_agent_report.pkl"))
    except Exception:
        latest_report = ""

    return {
        "dt": dt_model,
        "lr": lr_model,
        "nlp": nlp_pipeline,
        "ann": ann_model,
        "le": le,
        "scaler": scaler_bundle["scaler"],
        "columns": scaler_bundle["columns"],
        "segments": summary_bundle["segments"],
        "models": summary_bundle["models"],
        "graph": summary_bundle["graph"],
        "blueprint": crew_blueprint,
        "report": latest_report,
    }


@st.cache_resource
def build_in_memory_rag(segments_df, graph_df):
    corpus = []
    tiers = ["Bronze", "Silver", "Gold", "VIP"]
    top_nodes = [
        n for n in graph_df.index.astype(str).tolist() if n not in tiers
    ] or ["electronics", "fashion", "home", "mobile"]

    strategy_notes = {
        "Bronze": "low engagement churn risk welcome coupon free shipping cart reminder",
        "Silver": "mid engagement standard basket bundle offer cross sell category upgrade",
        "Gold": "high engagement loyal repeat shopper points reward personalized offer",
        "VIP": "champion high spend frequent order priority support early campaign access",
    }

    for idx, tier in enumerate(tiers):
        score_val = (
            float(segments_df.loc[tier, "Behavioral_Score"])
            if tier in segments_df.index and "Behavioral_Score" in segments_df.columns
            else round(0.2 * (idx + 1), 3)
        )
        for cat in top_nodes[:6]:
            doc = (
                f"Tier: {tier} | Behavioral_Score: {score_val:.3f} | "
                f"Category_Focus: {cat} | Profile: {strategy_notes.get(tier, '')}"
            )
            corpus.append({"tier": tier, "category": cat, "text": doc})

    mem_df = pd.DataFrame(corpus)
    vec = TfidfVectorizer()
    mat = vec.fit_transform(mem_df["text"])
    return mem_df, vec, mat


st.title("🤖 CrewAI E-Ticaret Müşteri Davranışı ve Çoklu Ajan Sistemi")
st.markdown(
    "**2020–2026 E-Ticaret Müşteri Davranışı** veri seti üzerinde eğitilmiş "
    "**ML (`DecisionTree`, `LogisticRegression`), NLP (`TF-IDF Pipeline`), "
    "Deep Learning (`ANN`)** modelleri ve **ChromaDB gerektirmeyen hafif bellek içi RAG + "
    "Çoklu Ajan (CrewAI)** karar destek arayüzü."
)

try:
    artifacts = load_artifacts()
except Exception as err:
    st.error(
        f"Hugging Face Hub (`{REPO_ID}`) üzerinden model dosyaları yüklenemedi. "
        f"Hugging Face `saved_models_crewai/` klasöründeki model dosyaları okunurken sürüm veya bağlantı hatası oluştu. Hata: {err}"
    )
    st.stop()

segments_df = artifacts["segments"]
models_df = artifacts["models"]
graph_df = artifacts["graph"]
feature_cols = artifacts["columns"]
mem_df, rag_vec, rag_mat = build_in_memory_rag(segments_df, graph_df)

best_row = models_df.sort_values("Accuracy", ascending=False).iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Aktif Müşteri Katmanı", f"{len(segments_df)} Segment")
c2.metric("En Başarılı Model", str(best_row["Model"]))
c3.metric("En Yüksek Test Doğruluğu", f"%{float(best_row['Accuracy']) * 100:.2f}")
c4.metric("Ağ Merkezi (PageRank #1)", str(graph_df.index[0]))

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Segment & Model Analitiği",
        "🕸️ NetworkX Kategori Çizgesi",
        "🎯 Canlı Müşteri Değer Tahmini",
        "🤝 CrewAI Çoklu Ajan & Hafıza (RAG)",
    ]
)

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Müşteri Segment Katmanları (Bronze → VIP)")
        st.dataframe(segments_df, use_container_width=True)
        if "Behavioral_Score" in segments_df.columns:
            fig_seg, ax_seg = plt.subplots(figsize=(6, 3.8))
            ax_seg.barh(
                segments_df.index.astype(str),
                segments_df["Behavioral_Score"],
                color="#7c3aed",
            )
            ax_seg.set_xlabel("Ortalama Behavioral_Score")
            ax_seg.set_title("Katmanlara Göre Davranışsal Yoğunluk Skoru")
            plt.tight_layout()
            st.pyplot(fig_seg)

    with col_b:
        st.subheader("ML, NLP ve ANN Deep Learning Karşılaştırması")
        st.dataframe(models_df.round(4), use_container_width=True)
        fig_mod, ax_mod = plt.subplots(figsize=(6, 3.8))
        ax_mod.barh(
            models_df["Model"],
            models_df["Accuracy"],
            color=["#16a34a", "#2563eb", "#f97316", "#7c3aed"][: len(models_df)],
        )
        ax_mod.set_xlim(0, 1.05)
        ax_mod.set_xlabel("Test Doğruluk Skoru (Accuracy)")
        ax_mod.set_title("Model Doğruluk Karşılaştırması")
        plt.tight_layout()
        st.pyplot(fig_mod)

with tab2:
    col_g1, col_g2 = st.columns([1, 1.3])
    with col_g1:
        st.subheader("NetworkX Merkeziyet ve PageRank Tablosu")
        st.dataframe(graph_df.head(12).round(4), use_container_width=True)
    with col_g2:
        st.subheader("Segment – Kategori Merkeziyet Yıldız Görünümü")
        G_vis = nx.Graph()
        tiers = [t for t in graph_df.index.astype(str) if t in ["Bronze", "Silver", "Gold", "VIP"]]
        cats = [n for n in graph_df.index.astype(str) if n not in tiers][:8]
        for t in tiers or ["VIP", "Gold"]:
            for c in cats:
                w = float(graph_df.loc[c, "pagerank"]) if c in graph_df.index else 0.05
                G_vis.add_edge(t, c, weight=w)
        pos = nx.spring_layout(G_vis, seed=42)
        fig_g, ax_g = plt.subplots(figsize=(7, 5))
        sizes = [
            600 + 9000 * float(graph_df.loc[n, "pagerank"])
            if n in graph_df.index
            else 650
            for n in G_vis.nodes()
        ]
        nx.draw_networkx_nodes(G_vis, pos, node_size=sizes, node_color="goldenrod", alpha=0.9, ax=ax_g)
        nx.draw_networkx_edges(G_vis, pos, alpha=0.35, edge_color="gray", ax=ax_g)
        nx.draw_networkx_labels(G_vis, pos, font_size=8, ax=ax_g)
        ax_g.axis("off")
        st.pyplot(fig_g)

with tab3:
    st.subheader("Canlı Yüksek Değerli Müşteri Tahmini (Tablosal + NLP + ANN)")
    st.caption(
        "Eğitilen `StandardScaler`, `DecisionTree`, `LogisticRegression`, `ANN Deep Learning` "
        "ve `NLP_TFIDF_Pipeline` modelleriyle API anahtarsız anlık tahmin üretir."
    )

    numeric_like = [c for c in feature_cols if "_" not in c or c in ["Order_Year", "Order_Month"]]
    dummy_like = [c for c in feature_cols if c not in numeric_like]

    input_values = {c: 0.0 for c in feature_cols}
    col_f1, col_f2 = st.columns(2)

    with col_f1:
        st.markdown("**Sayısal Müşteri Göstergeleri**")
        scaler_means = getattr(artifacts["scaler"], "mean_", np.zeros(len(feature_cols)))
        scaler_stds = getattr(artifacts["scaler"], "scale_", np.ones(len(feature_cols)))
        for c in feature_cols[: min(6, len(feature_cols))]:
            idx = feature_cols.index(c)
            default_val = float(round(scaler_means[idx], 2))
            step_val = float(max(0.1, round(scaler_stds[idx] / 5.0, 2)))
            input_values[c] = st.number_input(f"{c}", value=default_val, step=step_val)

    with col_f2:
        st.markdown("**Aktif Kategori / Kanal Seçimi ve NLP Profil Metni**")
        if len(feature_cols) > 6:
            selected_flags = st.multiselect(
                "Aktif Kategorik Özellikler (One-Hot)",
                options=feature_cols[6:],
                default=feature_cols[6:7],
            )
            for fl in selected_flags:
                input_values[fl] = 1.0

        profile_text = st.text_input(
            "Müşteri Davranış Profil Metni (NLP Pipeline İçin)",
            value="electronics credit_card quantity_high session_high rating_high",
        )

    if st.button("🚀 Tüm Modellerle Tahmin Üret", type="primary"):
        row_df = pd.DataFrame([input_values], columns=feature_cols)
        row_scaled = artifacts["scaler"].transform(row_df)

        dt_pred = int(artifacts["dt"].predict(row_scaled)[0])
        lr_prob = float(artifacts["lr"].predict_proba(row_scaled)[0][1])
        ann_prob = float(artifacts["ann"].predict(row_scaled, verbose=0)[0][0])
        nlp_prob = float(artifacts["nlp"].predict_proba([profile_text.lower()])[0][1])

        ensemble_prob = (lr_prob + ann_prob + nlp_prob) / 3.0
        tier_pred = (
            "VIP"
            if ensemble_prob >= 0.75
            else ("Gold" if ensemble_prob >= 0.50 else ("Silver" if ensemble_prob >= 0.28 else "Bronze"))
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decision Tree Sınıfı", "Yüksek Değer (1)" if dt_pred == 1 else "Standart (0)")
        m2.metric("Logistic Regression Olasılığı", f"%{lr_prob * 100:.1f}")
        m3.metric("ANN Deep Learning Olasılığı", f"%{ann_prob * 100:.1f}")
        m4.metric("NLP TF-IDF Olasılığı", f"%{nlp_prob * 100:.1f}")

        st.success(
            f"**Birleşik Ajan Kararı:** Müşteri Tahmini Segment Katmanı **{tier_pred}** "
            f"(Bileşik Yüksek Değer Olasılığı: **%{ensemble_prob * 100:.1f}**)"
        )

with tab4:
    st.subheader("Hafif Bellek İçi RAG Arama & CrewAI Çoklu Ajan Raporu")
    st.caption(
        "Harici `ChromaDB` klasörü veya API anahtarı gerektirmeden bellek içi TF-IDF kosinüs "
        "benzerliğiyle müşteri hafızasını sorgular ve 3 uzman ajanın strateji çıktısını sunar."
    )

    rag_query = st.text_input(
        "Müşteri Hafızasında Anlamsal Arama Sorgusu:",
        value="VIP high spend loyal repeat shopper campaign",
    )
    q_vec = rag_vec.transform([rag_query.lower()])
    sims = cosine_similarity(q_vec, rag_mat).flatten()
    top_idx = sims.argsort()[::-1][:3]

    st.markdown("**En Yakın 3 Müşteri Hafıza Kaydı (In-Memory RAG):**")
    for rank, i in enumerate(top_idx, start=1):
        st.code(f"[{rank}] (Benzerlik: {sims[i]:.3f}) {mem_df.iloc[i]['text']}")

    st.markdown("### CrewAI Çoklu Ajan Strateji Çıktısı")
    if artifacts["report"]:
        st.markdown(artifacts["report"])
    else:
        st.markdown(
            f"""
            * **Veri Analisti Ajanı:** En yüksek doğruluk `{best_row['Model']}` modelinde (`%{float(best_row['Accuracy'])*100:.2f}`) elde edilmiştir.
            * **Müşteri Sadakati Ajanı:** `Bronze` müşteriler için kargo bedava eşiği ve kupon, `VIP` müşteriler için erken erişim ve özel müşteri temsilcisi önerilir.
            * **Büyüme Stratejisti Ajanı:** Ağ merkeziyetinde öne çıkan `{graph_df.index[0]}` düğümü üzerinden çapraz satış paketleri kurgulanmalıdır.
            """
        )
