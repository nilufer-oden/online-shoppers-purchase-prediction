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
    return f"{value:,}".replace(",", ".")


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


@st.cache_resource
def load_demo():
    model, report, source = load_demo_model()
    development, test = load_splits()
    features = test[SELECTED_FEATURES]
    scores = model.predict_proba(features)[:, 1]
    examples = {
        "Örnek A · düşük ihtimal": features.iloc[abs(scores - pd.Series(scores).quantile(0.25)).argmin()].to_dict(),
        "Örnek B · yüksek ihtimal": features.iloc[scores.argmax()].to_dict(),
    }
    known = development[SELECTED_FEATURES]
    choices = {
        "TrafficType": sorted(known["TrafficType"].unique().tolist()),
        "Month": [month for month in MONTHS if month in set(known["Month"])],
        "VisitorType": sorted(known["VisitorType"].unique().tolist()),
    }
    return model, report, source, examples, choices


st.set_page_config(page_title="Satın Alma Niyeti | BİL4011", page_icon="🛍️", layout="wide")
st.markdown(
    """
    <style>
    :root { --ink:#14243a; --muted:#627187; --line:#e3eaf2; --blue:#2457d6; }
    [data-testid="stAppViewContainer"] { background:radial-gradient(circle at 85% 0%,rgba(36,87,214,.06),transparent 27rem),#f5f7fb; }
    [data-testid="stHeader"] { background:rgba(245,247,251,.82); }
    .block-container { max-width:1220px; padding-top:2.1rem; padding-bottom:4rem; }
    h1,h2,h3 { color:var(--ink); letter-spacing:-.025em; }
    p,label,[data-testid="stCaptionContainer"] { color:var(--muted); }
    .hero { position:relative; overflow:hidden; color:white; padding:2.3rem 2.6rem; border-radius:24px; margin:.3rem 0 1.4rem; background:linear-gradient(118deg,#10233f 0%,#183d72 62%,#2457d6 100%); box-shadow:0 16px 38px rgba(20,45,82,.16); }
    .hero:after { content:""; position:absolute; width:310px; height:310px; border-radius:50%; right:-72px; top:-165px; border:1px solid rgba(255,255,255,.16); box-shadow:0 0 0 34px rgba(255,255,255,.035),0 0 0 72px rgba(255,255,255,.025); }
    .hero-kicker { color:#a9c7ff; font-size:.76rem; font-weight:750; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.8rem; }
    .hero-title { color:#fff; font-size:clamp(2rem,4vw,3.15rem); line-height:1.08; font-weight:760; margin:0; }
    .hero-copy { color:#dce8fb; font-size:1.03rem; max-width:760px; margin:.9rem 0 0; line-height:1.65; }
    .section-kicker { color:#2457d6; font-size:.73rem; font-weight:760; letter-spacing:.13em; text-transform:uppercase; margin:.2rem 0 .5rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:rgba(255,255,255,.88); border:1px solid var(--line); border-radius:18px; box-shadow:0 5px 18px rgba(23,44,72,.035); }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:1rem 1.15rem; box-shadow:0 5px 16px rgba(23,44,72,.035); }
    [data-testid="stMetricLabel"] { color:#66758b; font-size:.82rem; }
    [data-testid="stMetricValue"] { color:var(--ink); font-weight:740; }
    [data-testid="stFormSubmitButton"] button[kind="primary"] { min-height:3rem; border-radius:11px; font-weight:700; letter-spacing:.01em; background:linear-gradient(105deg,#2457d6,#1744b2); border:0; box-shadow:0 7px 16px rgba(36,87,214,.18); }
    [data-testid="stFormSubmitButton"] button[kind="primary"]:hover { background:#173f9c; border-color:#173f9c; transform:translateY(-1px); }
    .result-card { border:1px solid #dce6f4; border-radius:18px; padding:1.4rem 1.55rem; background:linear-gradient(135deg,#fff 0%,#f7faff 100%); box-shadow:0 8px 24px rgba(23,44,72,.045); margin:1.2rem 0 .7rem; }
    .result-label { color:#63738a; font-size:.76rem; font-weight:760; letter-spacing:.12em; text-transform:uppercase; }
    .result-title { color:#14243a; font-size:1.45rem; font-weight:750; margin:.45rem 0 .15rem; }
    .result-copy { color:#66758b; margin:0; }
    .result-positive { border-left:5px solid #e49a31; }
    .result-negative { border-left:5px solid #36a88a; }
    div[data-testid="stAlert"] { border-radius:12px; }
    @media (max-width:700px) { .block-container { padding:1rem 1rem 3rem; } .hero { padding:1.6rem 1.35rem; border-radius:18px; } }
    </style>
    """,
    unsafe_allow_html=True,
)

model, report, source, examples, choices = load_demo()
threshold = report["threshold"]

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">BİL4011 · Makine Öğrenmesi Final Projesi</div>
      <h1 class="hero-title">Çevrim içi alışverişte<br>satın alma niyeti</h1>
      <p class="hero-copy">Bir e-ticaret ziyaretinin özetini inceleyin. Modelin tahminini, karar eşiğini ve bu sonucun nasıl yorumlanacağını keşfedin.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
summary = st.columns(3)
summary[0].metric("Ana model", report["model"])
summary[1].metric("Karar eşiği", percent(threshold))
summary[2].metric("Kullanılan özellik", f"{len(report['features'])} değişken")

st.markdown('<div class="section-kicker">01 · ZİYARETİ TANIMLA</div>', unsafe_allow_html=True)
st.markdown("Test verisinden bir örnek seçin veya alanları değiştirerek kendi senaryonuzu oluşturun.")
example = st.radio("Örnek ziyaret", list(examples), horizontal=True, label_visibility="collapsed")
defaults = examples[example]
st.caption("Örnekler, modelin eğitim sırasında görmediği test ziyaretlerinden alınmıştır.")

with st.container(border=True):
    with st.form(key=f"session_{example}"):
        page, behavior, context = st.columns([1.15, 1, 1], gap="large")
        counts, durations, categories = {}, {}, {}
        with page:
            st.subheader("Sayfa etkinliği")
            for name, label in PAGES:
                counts[name] = st.number_input(f"{label} sayfası sayısı", min_value=0, max_value=1000, value=int(defaults[name]), key=f"{example}_{name}")
                minutes = st.number_input(f"{label} süre (dakika)", min_value=0.0, max_value=1500.0, value=round(float(defaults[f"{name}_Duration"]) / 60, 2), step=0.5, format="%.2f", key=f"{example}_{name}_Duration")
                durations[f"{name}_Duration"] = minutes * 60
        with behavior:
            st.subheader("Ziyaret davranışı")
            bounce = st.number_input("Hemen çıkma oranı (%)", min_value=0.0, max_value=20.0, value=float(defaults["BounceRates"]) * 100, step=0.1, format="%.2f", help="Ziyaret edilen sayfalara girip başka hiçbir şeye tıklamadan ayrılanların ortalama oranı. Veride en fazla %20.", key=f"{example}_bounce")
            exit_rate = st.number_input("Çıkış oranı (%)", min_value=0.0, max_value=20.0, value=float(defaults["ExitRates"]) * 100, step=0.1, format="%.2f", help="Gezilen sayfaların tüm ziyaretlerde son sayfa olma oranı. Kişinin tek başına davranışını değil, sayfaların genel özelliğini ölçer.", key=f"{example}_exit")
            special_day = st.slider("Özel güne yakınlık", 0.0, 1.0, float(defaults["SpecialDay"]), 0.2, help="0: özel bir güne yakın değil. 1: Anneler Günü veya Sevgililer Günü gibi bir güne çok yakın.", key=f"{example}_special")
        with context:
            st.subheader("Ziyaret bağlamı")
            for name, label, labels, tip in [
                ("Month", "Ay", MONTHS, None),
                ("VisitorType", "Ziyaretçi türü", VISITORS, None),
                ("TrafficType", "Trafik kaynağı kodu", {}, "Ziyaretçinin siteye nereden geldiğini gösteren veri kümesi kodu."),
            ]:
                categories[name] = st.selectbox(label, choices[name], index=choices[name].index(defaults[name]), format_func=lambda option, labels=labels: labels.get(option, str(option)), help=tip, key=f"{example}_{name}")
        submitted = st.form_submit_button("Tahmini göster", type="primary", use_container_width=True)

if submitted:
    problems = [f"{label} sayfası sayısı 0 iken bu sayfalarda süre olamaz." for name, label in PAGES if counts[name] == 0 and durations[f"{name}_Duration"] > 0]
    if problems:
        for problem in problems:
            st.error(problem)
    else:
        row = pd.DataFrame([{**counts, **durations, **categories, "BounceRates": bounce / 100, "ExitRates": exit_rate / 100, "SpecialDay": special_day}], columns=SELECTED_FEATURES)
        probability = float(model.predict_proba(row)[0, 1])
        above = probability >= threshold
        result_title = "Öncelikli ziyaretçi" if above else "Eşiğin altında"
        result_detail = "Tahmin edilen olasılık karar eşiğine ulaştı. Bu etiket kesinlik veya gerçek zamanlı tahmin değildir." if above else "Tahmin edilen olasılık karar eşiğinin altında. Bu sonuç tek bir ziyaret için kesin hüküm vermez."
        result_class = "result-positive" if above else "result-negative"
        st.markdown(f'<div class="result-card {result_class}"><div class="result-label">Model değerlendirmesi</div><div class="result-title">{result_title}</div><p class="result-copy">{result_detail}</p></div>', unsafe_allow_html=True)
        left, right = st.columns(2)
        left.metric("Tahmini satın alma olasılığı", percent(probability))
        right.metric("Karar eşiği", percent(threshold))
        st.progress(min(max(probability, 0.0), 1.0), text="Tahmin edilen olasılık")
        st.caption(f"Olasılıklar geliştirme verisiyle kalibre edilmiştir; tek bir ziyaret için kesin oran değildir. Test kümesindeki gerçek satın alma oranı {percent(report.get('test', {}).get('actual_rate', 0.156))}. Eşik, geliştirme verisinde F1 ölçütüne göre seçilmiştir. Eşik üzerindeki ziyaretçilerin de çoğu satın almayabilir.")

with st.expander("Model ve değerlendirme ayrıntıları"):
    params = ", ".join(f"{key}={value}" for key, value in report["params"].items())
    st.write(f"{report['model']} ({params}), isotonic kalibrasyon ve {percent(threshold)} karar eşiği kullanıyor. Lojistik regresyon, Random Forest ve XGBoost aynı veri bölmesi ve 5 katlı çapraz doğrulama ile karşılaştırıldı. Random Forest, projede kullanılan ana model olarak korundu. PageValues, satın alma sonrasında oluşabilecek bilgi sızıntısı riski nedeniyle ana modele dahil edilmedi.")
    test_metrics = report.get("test")
    if test_metrics is None:
        st.warning("Model bu ortamda yeniden eğitildi; bu nedenle kayıtlı modele ait test metrikleri gösterilmiyor. Değerlendirme ayrıntıları için proje deposundaki models/metrics.json dosyasına bakın.")
    else:
        columns = st.columns(4)
        columns[0].metric("ROC-AUC", decimal(test_metrics["roc_auc"]))
        columns[1].metric("F1", decimal(test_metrics["f1"]))
        columns[2].metric("İsabet (precision)", percent(test_metrics["precision"]))
        columns[3].metric("Yakalama (recall)", percent(test_metrics["recall"]))
        buyers = test_metrics["caught_buyers"] + test_metrics["missed_buyers"]
        total = buyers + test_metrics["false_alarms"] + test_metrics["true_negatives"]
        st.caption(f"{number(total)} test ziyaretindeki {number(buyers)} gerçek alıcının {number(test_metrics['caught_buyers'])} tanesi yakalandı; {number(test_metrics['false_alarms'])} yanlış alarm oluştu. Test kümesi önceki geliştirme çalışmalarında da incelendiğinden tamamen bağımsız bir ölçüm değildir.")
