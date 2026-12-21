"""Türkçe satın alma niyeti demosu. Başlatmak için: python -m streamlit run app.py"""

import pandas as pd
import streamlit as st

from model import SELECTED_FEATURES, load_demo_model, load_splits

MONTHS = {
    "Jan": "Ocak", "Feb": "Şubat", "Mar": "Mart", "Apr": "Nisan", "May": "Mayıs",
    "June": "Haziran", "Jul": "Temmuz", "Aug": "Ağustos", "Sep": "Eylül",
    "Oct": "Ekim", "Nov": "Kasım", "Dec": "Aralık",
}
VISITORS = {"New_Visitor": "Yeni ziyaretçi", "Returning_Visitor": "Geri dönen", "Other": "Diğer"}
PAGES = [
    ("Administrative", "Yönetim (hesap, üyelik)"),
    ("Informational", "Bilgi (kargo, iade, hakkımızda)"),
    ("ProductRelated", "Ürün"),
]


def percent(value):
    return f"%{100 * value:.1f}".replace(".", ",")


def number(value):
    """Türkçe binlik ayırıcı: 2441 -> 2.441"""
    return f"{value:,}".replace(",", ".")


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


@st.cache_resource
def load_demo():
    model, report, source = load_demo_model()
    development, test = load_splits()
    features = test[SELECTED_FEATURES]
    scores = model.predict_proba(features)[:, 1]
    # Örnekler modelin eğitimde görmediği test verisinden seçilir.
    examples = {
        "Örnek A · düşük ihtimal": features.iloc[abs(scores - pd.Series(scores).quantile(0.25)).argmin()].to_dict(),
        "Örnek B · yüksek ihtimal": features.iloc[scores.argmax()].to_dict(),
    }
    # Seçenekler modelin eğitildiği geliştirme verisinden gelir.
    known = development[SELECTED_FEATURES]
    choices = {
        "TrafficType": sorted(known["TrafficType"].unique().tolist()),
        "Month": [month for month in MONTHS if month in set(known["Month"])],
        "VisitorType": sorted(known["VisitorType"].unique().tolist()),
    }
    return model, report, source, examples, choices


st.set_page_config(page_title="Satın Alma Niyeti", page_icon="🛒", layout="wide")
st.title("Satın alma niyeti")
st.write(
    "Bitmiş bir e-ticaret ziyaretinin özetini gir, modelin bu ziyaretin satın almayla bitmiş olma "
    "ihtimalini nasıl gördüğünü incele. Veri ziyaret bittikten sonraki özetlerden oluştuğu için bu bir "
    "“biten ziyareti sınıflandırma” demosudur, ziyaret sürerken yapılan bir tahmin değildir."
)
model, report, source, examples, choices = load_demo()
threshold = report["threshold"]

example = st.radio("Doldurulmuş ziyaret örneği", list(examples), horizontal=True)
defaults = examples[example]
st.caption("Örnekler, modelin eğitimde görmediği test ziyaretlerinden seçildi. Alanları değiştirip kendi ziyaretini deneyebilirsin.")

with st.form(key=f"session_{example}"):
    page, behavior, context = st.columns(3)
    with page:
        st.subheader("Sayfalar")
        counts, durations = {}, {}
        for name, label in PAGES:
            counts[name] = st.number_input(
                f"{label} sayfası sayısı", min_value=0, max_value=1000, value=int(defaults[name]),
                key=f"{example}_{name}",
            )
            minutes = st.number_input(
                f"{label} sayfalarında toplam süre (dakika)",
                min_value=0.0, max_value=1500.0, value=round(float(defaults[f"{name}_Duration"]) / 60, 2),
                step=0.5, format="%.2f", key=f"{example}_{name}_Duration",
            )
            durations[f"{name}_Duration"] = minutes * 60
    with behavior:
        st.subheader("Davranış")
        bounce = st.number_input(
            "Hemen çıkma oranı (%)", min_value=0.0, max_value=20.0,
            value=float(defaults["BounceRates"]) * 100, step=0.1, format="%.2f",
            help="Ziyaret edilen sayfalara girip başka hiçbir şeye tıklamadan siteden ayrılanların ortalama oranı. "
                 "Veride en fazla %20.",
            key=f"{example}_bounce",
        )
        exit_rate = st.number_input(
            "Çıkış oranı (%)", min_value=0.0, max_value=20.0,
            value=float(defaults["ExitRates"]) * 100, step=0.1, format="%.2f",
            help="Ziyaret edilen sayfaların, tüm ziyaretlerde son sayfa olma oranının ortalaması. "
                 "Kişinin kendi davranışını değil, gezdiği sayfaların genel özelliğini ölçer. Veride en fazla %20.",
            key=f"{example}_exit",
        )
        special_day = st.slider(
            "Özel güne yakınlık", 0.0, 1.0, float(defaults["SpecialDay"]), 0.2,
            help="0: özel bir güne yakın değil. 1: Anneler Günü, Sevgililer Günü gibi bir güne çok yakın.",
            key=f"{example}_special",
        )
    with context:
        st.subheader("Ziyaret")
        categories = {}
        for name, label, labels, tip in [
            ("Month", "Ay", MONTHS, None),
            ("VisitorType", "Ziyaretçi türü", VISITORS, None),
            ("TrafficType", "Trafik kaynağı kodu", {},
             "Ziyaretçinin siteye nereden geldiği (reklam, arama motoru vb.). Veri setinde yalnızca numara olarak verilmiş."),
        ]:
            categories[name] = st.selectbox(
                label, choices[name], index=choices[name].index(defaults[name]),
                format_func=lambda option, labels=labels: labels.get(option, str(option)),
                help=tip, key=f"{example}_{name}",
            )
    submitted = st.form_submit_button("Tahmini göster", type="primary")

if submitted:
    problems = [
        f"{label} sayfası sayısı 0 iken bu sayfalarda süre olamaz."
        for name, label in PAGES
        if counts[name] == 0 and durations[f"{name}_Duration"] > 0
    ]
    if problems:
        for problem in problems:
            st.error(problem)
    else:
        row = pd.DataFrame([{
            **counts, **durations, **categories,
            "BounceRates": bounce / 100, "ExitRates": exit_rate / 100, "SpecialDay": special_day,
        }], columns=SELECTED_FEATURES)
        probability = float(model.predict_proba(row)[0, 1])
        above = probability >= threshold
        st.subheader(
            "Model kararı · Öncelikli ziyaretçi (eşiğin üzerinde)" if above
            else "Model kararı · Eşiğin altında"
        )
        left, right = st.columns(2)
        left.metric("Tahmini satın alma olasılığı", percent(probability))
        right.metric("Karar eşiği", percent(threshold))
        st.caption(
            f"Olasılıklar geliştirme verisiyle kalibre edildi, ancak tek bir ziyaret için kesin oran değildir; "
            f"gerçek oran farklı ziyaretçi gruplarında değişebilir. Karşılaştırma için test örneğindeki satın alma oranı "
            f"{percent(report.get('test', {}).get('actual_rate', 0.156))}. "
            f"Olasılık eşiğe ({percent(threshold)}) eşit veya üzerindeyse ziyaret “öncelikli” sayılır. "
            "Eşik, yakalanan alıcı ile yanlış alarm arasındaki dengeyi (F1) en iyi yapan değer olarak seçildi; "
            "öncelikli bir ziyaretçinin de büyük olasılıkla satın almamış olabileceğini unutma."
        )

with st.expander("Model ve test sonuçları"):
    params = ", ".join(f"{k}={v}" for k, v in report["params"].items())
    st.write(
        f"{report['model']} ({params}), 12 özellik, isotonic kalibrasyon, karar eşiği {percent(threshold)}. "
        "Lojistik regresyon, Random Forest ve XGBoost aynı veri bölmesi ve 5 katlı çapraz doğrulamayla, "
        "denenen ayarlar içinde karşılaştırıldı. Random Forest ile XGBoost arasındaki fark çok küçük olduğu için "
        "Random Forest korundu. Ağaç sayısı 100'de sabit, derinlik çapraz doğrulamayla seçildi. "
        "PageValues aynı ziyaretin satışından etkilenmiş olabileceği (güçlü sızıntı riski) için kullanılmıyor."
    )
    test = report.get("test")
    if test is None:
        st.warning(
            "Kayıtlı model bu bilgisayarda açılamadı, model aynı ayarlarla yeniden eğitildi ve eşik yeniden seçildi "
            f"({percent(threshold)}). Kayıtlı test sonuçları bu modele ait olmadığı için gösterilmiyor. "
            "Sonuçları üretmek için proje klasöründe `python model.py` çalıştır."
        )
    else:
        columns = st.columns(4)
        columns[0].metric("ROC-AUC", decimal(test["roc_auc"]))
        columns[1].metric("F1", decimal(test["f1"]))
        columns[2].metric("İsabet (precision)", percent(test["precision"]))
        columns[3].metric("Yakalama (recall)", percent(test["recall"]))
        buyers = test["caught_buyers"] + test["missed_buyers"]
        total = buyers + test["false_alarms"] + test["true_negatives"]
        st.caption(
            f"{number(total)} test ziyaretindeki {number(buyers)} gerçek alıcının {number(test['caught_buyers'])} tanesini "
            f"yakaladı ve {number(test['false_alarms'])} yanlış alarm verdi. Bu test verisi geliştirme sürecinde daha önce "
            "incelendi, bu yüzden sonuçlar tamamen bağımsız bir ölçüm sayılmamalı. Değerler models/metrics.json dosyasından okunur."
        )
