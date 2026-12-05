# Çevrim içi alışverişte satın alma niyeti

Bu BİL4011 final projesinin amacı, bir e-ticaret oturumunun satın almayla bitip bitmediğini tahmin etmek. Hedef sütun `Revenue`.

## Başlangıç

1. Proje klasörünü aç. Terminalde aşağıdaki komutları sırayla çalıştır.
2. JupyterLab'da önce `notebooks/01_veri_inceleme.ipynb`, ardından `notebooks/02_modelleme.ipynb` defterini aç. İkinci defter aynı veri bölümlerini kendisi oluşturur.
3. Hücreleri yukarıdan aşağıya çalıştır. Koddan önceki kısa açıklamalar her adımın ne yaptığını anlatır.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

`data/raw/online_shoppers_intention.csv` yüklenen arşivden çıkarılan ham veridir. `notebooks/` klasörü veri incelemesini içerir. `.gitignore` sanal ortamı ve Jupyter geçici dosyalarını sürüm kontrolü dışında tutar.

## Ödev adımları

- **01 — Veri inceleme.** Veri kalitesi, keşif grafikleri, PageValues incelemesi ve %60/%20/%20 stratified ayırma.
- **02 — Modelleme.** Ön işleme pipeline'ı, beş model ailesinde hiperparametre karşılaştırması, PageValues ile ve olmadan doğrulama deneyi, 5 katlı CV ve final test raporu. Kaydedilmiş çıktılar defterde görülebilir. Model seçimi sırasında ayrılan test bölümünü final hücresine kadar kullanma.
- **Demo.** Seçilen modeli Streamlit arayüzünde deneme ve sonuçları sunma.

Ana deney oturum düzeyinde sınıflandırmadır. Bir arayüzün gerçek zamanlı tahmin yapması için girişlerin tahmin anında erişilebilir olduğu ayrıca doğrulanmalıdır.

## Veri kaynağı

Sakar, C. ve Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tahmin demosu

Kurulumdan sonra proje klasöründe şu komutu çalıştır:

```bash
python -m streamlit run app.py
```

Tarayıcıda açılan sayfada **Örnek A** veya **Örnek B** ile başla. İstersen oturum değerlerini değiştirip **Tahmini göster** düğmesine bas. Uygulama seçilen modelin sınıfını ve 0–1 aralığındaki satın alma sınıfı skorunu gösterir. Sunum sırası ve demo anlatımı [sunum notlarında](docs/sunum-notlari.md).

Uygulama ilk açılışta `model.py` ile modelleme defterindeki Random Forest ayarlarını kullanarak aynı geliştirme bölümünde modeli eğitir. Streamlit modeli bellekte saklar ve sonraki tahminlerde yeniden kullanır. CSV depoda bulunduğu için çalışma sırasında harici veri indirmesi gerekmez.

### Final test özeti

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| 0,6538 | 0,2785 | 0,7618 | 0,6338 | 0,4078 | 0,7770 |

Beş katlı çapraz doğrulamada ortalama F1 0,4091, ortalama ROC-AUC 0,7697. Ayrıntılar, ROC eğrileri ve hata matrisi ikinci Jupyter defterinde.
