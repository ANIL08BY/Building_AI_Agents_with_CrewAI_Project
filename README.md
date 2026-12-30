# 🤖 Building AI Agents with CrewAI: E-Commerce Customer Behavior & Sales (2020–2026)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-building-ai-agents-with-crewai-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Building_AI_Agents_with_CrewAI_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Building_AI_Agents_with_CrewAI_Project)

Bu proje, **2020–2026 E-Ticaret Müşteri Davranışı ve Satış** veri seti üzerinde hiçbir harici **API Key** veya buluta yerel **ChromaDB** veritabanı klasörü taşıma gereksinimi olmadan çalışan uçtan uca bir **Veri Bilimi, Çizge Kuramı (`NetworkX`), Doğal Dil İşleme (NLP), Derin Öğrenme (`ANN`) ve Çoklu Yapay Zeka Ajanı (`CrewAI`)** karar destek sistemidir.

---

## 🔗 Proje Bağlantıları

* **🚀 Streamlit Canlı Uygulama:** [https://anil-building-ai-agents-with-crewai-project.streamlit.app/](https://anil-building-ai-agents-with-crewai-project.streamlit.app/)
* **🤗 Hugging Face Model Deposu:** [https://huggingface.co/Anl08By/Building_AI_Agents_with_CrewAI_Project/tree/main](https://huggingface.co/Anl08By/Building_AI_Agents_with_CrewAI_Project/tree/main)
* **💻 GitHub Kaynak Kodu:** [https://github.com/ANIL08BY/Building_AI_Agents_with_CrewAI_Project](https://github.com/ANIL08BY/Building_AI_Agents_with_CrewAI_Project)
* **📊 Kaggle Veri Seti:** [E-Commerce Customer Behavior and Sales 2020–2026](https://www.kaggle.com/datasets/meruvakodandasuraj/e-commerce-customer-behavior-and-sales-20202026)

---

## 🧠 Mimari ve Öne Çıkan Teknik Özellikler

1. **Veri Hazırlığı ve Alan Bilgisine Göre Aykırı Değer (Outlier) Yönetimi:**
   * Veri seti `kagglehub` ile doğrudan çekilmiş, modellemeye genelleme katkısı sunmayan tekil `ID` sütunları çıkarılmış ve eksik gözlemler çarpık dağılıma dayanıklı `median` / `mode` değerleriyle tamamlanmıştır.
   * Kutu grafikleri (`boxplot`) ile tespit edilen yüksek hacimli kurumsal/VIP siparişleri kaybetmemek için kayıt silmek yerine sürekli değişkenlerde **1.5 × IQR Baskılama (`clip`)** uygulanmıştır.
2. **Özellik Mühendisliği (Feature Engineering):**
   * Zaman serisi bileşenleri (`Order_Year`, `Order_Month`), bileşik **Davranışsal Yoğunluk Skoru (`Behavioral_Score`)**, **Birim Etkileşim Oranı (`Interaction_Ratio`)**, **Ortalamadan Sapma (`Deviation_From_Mean`)** ve 4 kademeli **Müşteri Segment Katmanı (`Customer_Tier`: Bronze, Silver, Gold, VIP)** türetilmiştir.
3. **Çizge Kuramı (`NetworkX`) ile Segment – Kategori Ağı:**
   * Müşteri sadakat katmanları ile ürün/kanal kategorileri arasındaki etkileşim ağı kurularak `PageRank`, `degree`, `betweenness` ve `closeness` merkeziyet liderleri hesaplanmıştır.
4. **Geleneksel ML, NLP ve ANN Deep Learning Karşılaştırması:**
   * Eğitim/test ayrımı sonrası `StandardScaler` ile ölçeklendirilen özellikler üzerinde **`DecisionTreeClassifier`**, **`LogisticRegression`**, **`NLP_TFIDF_Pipeline` (`TfidfVectorizer + LogisticRegression`)** ve `EarlyStopping` destekli **`ANN - Deep Learning` (`Sequential`: `32-16-8` `ReLU` + `Sigmoid`)** modelleri eğitilerek karşılaştırılmıştır.
5. **API Anahtarsız CrewAI & Hafif Bulut RAG Mimarisi:**
   * Eğitim ortamında `ollama.list()` ile yerel dil modeli otomatik tespit edilerek **E-Ticaret Veri Analisti**, **Müşteri Sadakati Uzmanı** ve **E-Ticaret Büyüme Stratejisti** ajanları çalıştırılmıştır.
   * Streamlit arayüzü, modelleri doğrudan Hugging Face `saved_models_crewai/` alt klasöründen otomatik indirir ve SQLite/ChromaDB sürüm çakışmalarını önleyen bellek içi TF-IDF kosinüs benzerliğiyle anlık RAG araması yapar.

---

## 📂 Depo Yapısı ve Kaydedilen Modeller (`saved_models_crewai/`)

Hugging Face deposundaki `saved_models_crewai/` klasöründe yer alan üretim dosyaları:

* `decision_tree_model.pkl` – Eğitilmiş Karar Ağacı sınıflandırıcısı
* `logistic_regression_model.pkl` – Eğitilmiş Lojistik Regresyon modeli
* `nlp_behavior_pipeline.pkl` – Müşteri davranış profili TF-IDF + Lojistik Regresyon hattı
* `ann_deep_learning_model.keras` – Eğitilmiş Keras Yapay Sinir Ağı modeli
* `standard_scaler.pkl` – Özellik listesi ve `StandardScaler` nesnesi
* `label_encoder.pkl` – Müşteri segment katmanı kodlayıcısı
* `analytics_summary.pkl` – Segment profilleri, model karşılaştırma ve `NetworkX` merkeziyet tabloları
* `crew_blueprint.pkl` & `latest_agent_report.pkl` – Çoklu ajan yapılandırması ve strateji raporu

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
git clone https://github.com/ANIL08BY/Building_AI_Agents_with_CrewAI_Project.git
cd Building_AI_Agents_with_CrewAI_Project
pip install -r requirements.txt
streamlit run app.py
```