# Çevrim içi alışverişte satın alma niyeti

Bu BİL4011 final projesinin amacı, bir e-ticaret oturumunun satın almayla bitip bitmediğini tahmin etmek. Hedef sütun `Revenue`.

## Başlangıç

1. Proje klasörünü aç. Terminalde aşağıdaki komutları sırayla çalıştır.
2. JupyterLab'da önce `notebooks/01_veri_inceleme.ipynb`, ardından `notebooks/02_modelleme.ipynb` ve `notebooks/03_esik_ve_model_dogrulama.ipynb` defterlerini aç. Her defter aynı veri bölümlerini kendisi oluşturur.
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
- **03 — Karar eşiği.** Çoğunluk sınıfı referansı, Random Forest ve iki XGBoost adayının iç içe doğrulaması, precision–recall eğrisi ve yanlış alarm karşılaştırması. Bu deney geliştirme verisinde yapıldı.
- **04 — Birleşik model.** Altı yeni oturum özelliği, ayrı model karşılaştırmaları ve iç doğrulamada ağırlığı seçilen Random Forest–XGBoost birleşimi.
- **05 — CatBoost.** Kategorik alanları doğrudan kullanan CatBoost, 4 ve 6 derinlik adayları ve iç doğrulamada erken durdurma. 04 numaralı defterle aynı dış katlarda ROC-AUC ve AP karşılaştırılır.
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


### Karar eşiği deneyi

[Üçüncü defterdeki](notebooks/03_esik_ve_model_dogrulama.ipynb) sonuçlar beş dış katın geliştirme sonuçlarıdır.

- Çoğunluk sınıfı kuralı %84,37 accuracy ile 1.526 satın almanın hiçbirini yakaladı.
- Random Forest, %65 recall hedefiyle seçilen eşiklerde varsayılan karara göre 468 daha az yanlış alarm verdi (2.912 → 2.444). Recall %74,77’den %67,89’a, yakalanan satın alma sayısı 1.141’den 1.036’ya geriledi. Precision %28,17’den %29,79’a çıktı.
- Ağırlıksız XGBoost, F1 için seçilen eşiklerde en yüksek ortalama F1’i elde etti (0,4193). Recall %62,71 oldu. ROC-AUC farkı küçüktü (XGBoost 0,7723, Random Forest 0,7697).
- Ağırlıklı XGBoost, %65 recall hedefiyle ortalama %69,92 recall ve 2.523 yanlış alarm verdi. Daha fazla satın alma yakalanacaksa Random Forest ile bu aday arasındaki tercih yanlış alarm maliyetine bağlı.

Demo, 02 numaralı defterde raporlanan Random Forest sürümünü kullanıyor. Yeni bir sürüm için bağımsız test skoru raporlamak üzere yeni, görülmemiş veri gerekir.


### Birleşik model deneyi

[Dördüncü defterde](notebooks/04_davranis_ve_birlesik_model.ipynb) toplam sayfa ve süre, ürün sayfası payı, ürün süresi payı ve sayfa başına süre gibi altı özellik değerlendirildi. Beş dış katın her birinde iç doğrulama, %75 Random Forest ve %25 XGBoost ağırlığını seçti. Birleşim geliştirme verisinde AP 0,3817, ROC-AUC 0,7770 ve F1 0,4252 verdi. Aynı deneydeki orijinal Random Forest'a göre 105 daha az yanlış alarm ve 10 daha fazla doğru satın alma tahmini elde edildi. Birleşik sürüm, yeni bağımsız veriyle doğrulanabilecek bir adaydır.


### CatBoost deneyi

[Beşinci defterde](notebooks/05_catboost_asiri_ogrenme.ipynb) CatBoost'un ROC-AUC ortalaması **0,7783**, AP ortalaması **0,3768** oldu. Aynı dış katlarda RF–XGBoost birleşiminin değerleri sırasıyla **0,7770** ve **0,3817**. CatBoost'un eğitim içi ROC-AUC ortalaması yaklaşık **0,8542** olsa da dış katlarda 0,85 hedefine ulaşılmadı. Önceki final test kullanılmadı ve demo modelinin seçimi bu deneyle değiştirilmedi.
