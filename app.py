"""Türkçe satın alma niyeti demosu. Başlatmak için: python -m streamlit run app.py"""

import pandas as pd
import streamlit as st

from model import FEATURES, train_demo_model

MONTHS = {
    "Jan": "Ocak", "Feb": "Şubat", "Mar": "Mart", "Apr": "Nisan", "May": "Mayıs",
    "June": "Haziran", "Jul": "Temmuz", "Aug": "Ağustos", "Sep": "Eylül",
    "Oct": "Ekim", "Nov": "Kasım", "Dec": "Aralık",
}
VISITORS = {"New_Visitor": "Yeni ziyaretçi", "Returning_Visitor": "Geri dönen", "Other": "Diğer"}


@st.cache_resource
def load_demo():
    model, features = train_demo_model()
    labels = model.predict(features)
    examples = {
        "Örnek A": features.iloc[(labels == 0).nonzero()[0][0]].to_dict(),
        "Örnek B": features.iloc[(labels == 1).nonzero()[0][0]].to_dict(),
    }
    choices = {
        name: sorted(features[name].unique().tolist())
        for name in ["OperatingSystems", "Browser", "Region", "TrafficType"]
    }
    choices["Month"] = [month for month in MONTHS if month in set(features["Month"])]
    choices["VisitorType"] = sorted(features["VisitorType"].unique().tolist())
    return model, examples, choices


st.set_page_config(page_title="Satın Alma Niyeti", page_icon="🛒", layout="wide")
st.title("Satın alma niyeti")
st.write("Bir e-ticaret oturumunun özetini girerek modelin hangi sınıfı tahmin ettiğini gör.")
model, examples, choices = load_demo()

example = st.radio("Doldurulmuş oturum örneği", list(examples), horizontal=True)
defaults = examples[example]
st.caption("Örnekler geliştirme verisinden seçildi. Alanları değiştirip kendi oturumunu deneyebilirsin.")

with st.form(key=f"session_{example}"):
    page, behavior, context = st.columns(3)
    with page:
        st.subheader("Sayfalar")
        counts = {}
        durations = {}
        for name, label in [
            ("Administrative", "Yönetim"), ("Informational", "Bilgi"), ("ProductRelated", "Ürün"),
        ]:
            counts[name] = st.number_input(
                f"{label} sayfası sayısı", min_value=0, value=int(defaults[name]),
                key=f"{example}_{name}",
            )
            duration = f"{name}_Duration"
            durations[duration] = st.number_input(
                f"{label} sayfalarında süre (sn)",
                min_value=0.0, value=float(defaults[duration]), step=1.0, format="%.3f",
                key=f"{example}_{duration}",
            )
    with behavior:
        st.subheader("Davranış")
        bounce = st.number_input(
            "Hemen çıkma oranı (%)", min_value=0.0, max_value=100.0,
            value=float(defaults["BounceRates"]) * 100, step=0.1, format="%.4f",
            key=f"{example}_bounce",
        )
        exit_rate = st.number_input(
            "Çıkış oranı (%)", min_value=0.0, max_value=100.0,
            value=float(defaults["ExitRates"]) * 100, step=0.1, format="%.4f",
            key=f"{example}_exit",
        )
        special_day = st.slider(
            "Özel güne yakınlık", 0.0, 1.0, float(defaults["SpecialDay"]), 0.2,
            key=f"{example}_special",
        )
    with context:
        st.subheader("Ziyaret")
        categories = {}
        for name, label, labels in [
            ("Month", "Ay", MONTHS),
            ("VisitorType", "Ziyaretçi türü", VISITORS),
            ("OperatingSystems", "İşletim sistemi kodu", {}),
            ("Browser", "Tarayıcı kodu", {}),
            ("Region", "Bölge kodu", {}),
            ("TrafficType", "Trafik türü kodu", {}),
        ]:
            categories[name] = st.selectbox(
                label, choices[name], index=choices[name].index(defaults[name]),
                format_func=lambda option, labels=labels: labels.get(option, str(option)),
                key=f"{example}_{name}",
            )
        weekend = st.checkbox(
            "Hafta sonu", value=bool(defaults["Weekend"]), key=f"{example}_weekend",
        )
    submitted = st.form_submit_button("Tahmini göster", type="primary")

if submitted:
    row = pd.DataFrame([{
        **counts, **durations, **categories,
        "BounceRates": bounce / 100, "ExitRates": exit_rate / 100,
        "SpecialDay": special_day, "Weekend": weekend,
    }], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    score = model.predict_proba(row)[0, 1]
    result = "Satın alır" if prediction == 1 else "Satın almaz"

    st.subheader(f"Model tahmini · {result}")
    st.metric("Satın alma sınıfı skoru", f"{score:.1%}")
    st.caption("Sınıf skoru, gerçek satın alma olasılığı olarak kalibre edilmedi.")

with st.expander("Model ve final test sonuçları"):
    st.write(
        "Sınıf ağırlıkları dengelenmiş Random Forest. "
        "PageValues, tahmin anında hesaplanabilirliği belirsiz olduğu için kullanılmıyor."
    )
    f1, auc, recall = st.columns(3)
    f1.metric("F1", "0,408")
    auc.metric("ROC-AUC", "0,777")
    recall.metric("Recall", "%76,2")
    st.caption("Kaynak 02_modelleme.ipynb defterindeki 2.441 oturumlu ayrılmış final test.")
