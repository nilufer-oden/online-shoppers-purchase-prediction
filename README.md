# Çevrim içi alışverişte satın alma niyeti

Bu BİL4011 final projesinin amacı, bir e-ticaret oturumunun satın almayla bitip bitmediğini tahmin etmek. Hedef sütun `Revenue`.

[Deney sonuçları ve model seçimi](#deney-raporu) · [Sunum notları](docs/sunum-notlari.md)

## Başlangıç

1. Proje klasörünü aç. Terminalde aşağıdaki komutları sırayla çalıştır.
2. JupyterLab'da `notebooks/` klasöründeki yedi defteri numara sırasıyla aç. Her defter kendi veri bölümlerini oluşturur.
3. Hücreleri yukarıdan aşağıya çalıştır. Koddan önceki kısa açıklamalar her adımın ne yaptığını anlatır.

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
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
- **06 — İleri modeller.** Erken durdurmalı MLP ve düzenlileştirilmiş XGBoost; KMeans uzaklıklarının sınıflandırmaya katkısı.
- **07 — Özellik önemi.** Permutation importance, korelasyon kontrolü, sade özellik setlerinin karşılaştırılması ve seçilen 12 özellikli modelin final testi.
- **Son model (`model.py`).** Üç model ailesinin aynı şartlarda GridSearchCV ile karşılaştırılması, Random Forest'ın derinlik ayarı, kalibrasyon, karar eşiği seçimi ve tek final testi. Ayrıntılar: [Son model](#son-model).
- **Demo.** Seçilen modeli Streamlit arayüzünde deneme ve sonuçları sunma.

Ana deney oturum düzeyinde sınıflandırmadır. Bir arayüzün gerçek zamanlı tahmin yapması için girişlerin tahmin anında erişilebilir olduğu ayrıca doğrulanmalıdır.

## Veri kaynağı

Sakar, C. ve Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Tahmin demosu

Kurulumdan sonra proje klasöründe şu komutu çalıştır:

```bash
python -m streamlit run app.py
```

Tarayıcıda açılan sayfada **Örnek A** veya **Örnek B** ile başla. Örnekler modelin eğitimde görmediği test ziyaretlerinden seçilir. İstersen değerleri değiştirip **Tahmini göster** düğmesine bas. Uygulama kalibre edilmiş satın alma olasılığını gösterir; olasılık karar eşiğine eşit veya üzerindeyse ziyareti “öncelikli ziyaretçi” olarak işaretler. %20 eşik, öncelikli ziyaretçilerin çoğunun yine de satın almadığı anlamına gelir. Sayfa sayısı 0 iken süre girilmesi gibi tutarsız girdiler reddedilir. Sunum sırası ve demo anlatımı [sunum notlarında](docs/sunum-notlari.md).

Uygulama [son modeli](#son-model) `models/demo_model.joblib` dosyasından, test sonuçlarını `models/metrics.json` dosyasından okur. Dosya yoksa, açılamıyorsa ya da `metrics.json` ile aynı eğitim koşusundan gelmiyorsa, model açılışta `metrics.json`'daki ayarlarla yeniden eğitilir ve eşik yeniden seçilir. Bu durumda kayıtlı test sonuçları bu modele ait olmadığı için uygulamada gösterilmez. Model seçimini baştan çalıştırıp her iki dosyayı yeniden üretmek için (yaklaşık 2 dakika):

```bash
python model.py
```

Kayıtlı pickle dosyaları yalnızca aynı scikit-learn sürümüyle güvenilir biçimde açılır. Bu yüzden `requirements.txt` scikit-learn sürümünü sabitler. CSV depoda bulunduğu için çalışma sırasında harici veri indirmesi gerekmez.

## Deney raporu

### Son model

**Görev tanımı.** Veri setindeki her satır bitmiş bir ziyaretin özetidir: süreler, sayfa sayıları ve oranlar ancak ziyaret bittikten sonra kesinleşir. Bu yüzden proje **biten bir ziyaretin satın almayla bitip bitmediğini sınıflandırır**. Ziyaret sürerken yapılan bir tahmin değildir; bunun için her tıklamayı ayrı tutan, zaman sıralı bir veri gerekir.

Defterlerdeki deneylerden çıkan dersler `model.py` içinde tek bir akışta toplandı. Ana model yine **Random Forest**:

1. **Karşılaştırma.** Lojistik regresyon (C: 0,01–10), Random Forest ve XGBoost (ağaç sayısı 25/50/100/200, derinlik 3/5/8/12, XGBoost öğrenme hızı 0,1 sabit) aynı 12 özellik, aynı ön işleme ve aynı 5 katla GridSearchCV ile denendi. Ölçü ROC-AUC. Karşılaştırma yalnızca bu denenen ayarlar içinde geçerlidir; diğer parametreler varsayılan değerlerinde kaldı.
2. **Random Forest seçimi.** XGBoost aramada en yüksek skoru aldı (0,7771), en iyi Random Forest 0,7758 idi. Fark çok küçük olduğu ve Random Forest'ın anlatımı daha kolay olduğu için Random Forest korundu. Bu, ölçümden çok pratik bir tercihtir.
3. **Ağaç sayısı sabit, derinlik ayarlı.** Ağaç sayısını 25'ten 200'e çıkarmak ROC-AUC'yi yalnızca yaklaşık 0,01 artırdı. Bu yüzden ağaç sayısı **100**'de sabit tutuldu, yalnızca derinlik arandı: derinlik 3 → 0,7509, 5 → 0,7645, 8 → 0,7739, **12 → 0,7744**. Kullanılan ayarın (100 ağaç, derinlik 12) kendi CV ROC-AUC'si **0,7744**.
4. **Kalibrasyon.** Sınıf ağırlığı kaldırıldı ve model isotonic kalibrasyonla sarıldı (`CalibratedClassifierCV`, 5 kat; uygulamada 5 kalibre ormanın ortalaması kullanılır). Testte ortalama tahmin %15,8, gerçek oran %15,6, Brier skoru 0,114. Tahmin gruplarına göre gerçek oranlar `docs/kalibrasyon-son-model.png` grafiğinde: örneğin %10–20 denen 693 ziyaretin %14,7'si, %20–30 denen 445 ziyaretin %26,5'i satın aldı. %60'ın üzerinde 10'dan az ziyaret olduğu için bu bölge güvenilir değildir.
5. **Karar eşiği.** Eşik, geliştirme verisindeki kalibre çapraz doğrulama tahminlerinde F1'i en yüksek yapan değer olarak %10–%90 arasında (%5 adımlarla) seçildi: **%20**. F1, kaçırılan alıcı ile yanlış alarmı eşit önemde sayar; gerçek bir işte bu oran maliyete göre değiştirilmelidir.

| Model (5 katlı CV ROC-AUC, kalibrasyonsuz) | Ayar | PageValues hariç | PageValues dahil |
| --- | --- | --- | --- |
| XGBoost | 100 ağaç, derinlik 5 | 0,7771 | 0,9325 (50 ağaç) |
| Random Forest (aramanın en iyisi) | 200 ağaç, derinlik 12 | 0,7758 | 0,9286 |
| **Random Forest (kullanılan)** | **100 ağaç, derinlik 12** | **0,7744** | 0,9266 |
| Lojistik regresyon | C = 0,1 | 0,7487 | 0,9138 |

**Test sonuçları (2.441 ziyaret, 382 alıcı):**

| Model | ROC-AUC | F1 | Precision | Recall | Yakalanan | Yanlış alarm |
| --- | --- | --- | --- | --- | --- | --- |
| Önceki demo (RF 150 ağaç, derinlik 8, sınıf ağırlıklı, eşik %50) | 0,7777 | 0,4109 | 0,2807 | 0,7670 | 293 | 751 |
| **Son model (RF 100 ağaç, derinlik 12, kalibre, eşik %20)** | 0,7822 | 0,4343 | 0,3243 | 0,6571 | 251 | 523 |
| Ek sonuç: PageValues dahil (eşik %35) | 0,9326 | 0,6908 | 0,6595 | 0,7251 | 277 | 143 |

**Nasıl okunmalı?**

- **Bu bir takas, net bir iyileşme değil.** ROC-AUC farkı (0,778 → 0,782) 382 alıcılık bir testte gürültü düzeyindedir; iki model alıcıları neredeyse aynı iyilikte sıralar. Değişen, çalışma noktasıdır: son model 228 daha az yanlış alarm verir, karşılığında 42 alıcıyı daha kaçırır. F1'in yükselmesi de eşiğin F1'e göre seçilmesinden gelir. Hangisinin daha iyi olduğu, bir alıcıyı kaçırmanın bir yanlış alarma göre ne kadar pahalı olduğuna bağlıdır.
- **Accuracy neden kullanılmıyor?** Son modelin accuracy'si %73,2'dir. Herkese "almaz" diyen model ise %84,4 alır ama hiçbir alıcıyı bulmaz.
- **Test verisi tamamen bağımsız değil.** Aynı 2.441 ziyaret daha önce 02 ve 07 numaralı defterlerde ve kalibrasyon, eşik, özellik önemi, hata analizi gibi incelemelerde kullanıldı. Bu incelemeler sınıf ağırlığını kaldırma ve kalibrasyon ekleme kararlarını etkiledi. Kodda model, derinlik ve eşik seçimi test verisini kullanmaz, ancak test sonuçları daha önce incelenmiş bir test kümesine aittir. Gerçekten bağımsız bir ölçüm için yeni ziyaret verisi gerekir.
- **PageValues.** Ana modelde kullanılmıyor. Değer, aynı ziyaretin satın alma işleminden etkilenmiş olabilir; bu **güçlü bir sızıntı riskidir**, ancak veri setinde nasıl hesaplandığı belgelenmediği için kanıtlanamaz. Dahil sürüm yalnızca duyarlılık analizi olarak raporlanır. Model ve ayar seçiminin ROC-AUC'ye etkisi (en iyi aile skorları arasında yaklaşık 0,03), PageValues'un etkisinin (yaklaşık 0,15) çok altındadır.

`models/metrics.json` tüm sayıları, derinlik aramasını ve kalibrasyon gruplarını içerir. Grafiği yeniden üretmek için `python model.py` ardından `python kalibrasyon_grafigi.py` çalıştır.

Aşağıdaki bölümler bu son modele götüren önceki deneylerdir ve **önceki modellerle** yapılmıştır.


### Veri ve değerlendirme yöntemi

Ham veri 12.330 oturum içeriyordu ve satın alma oranı %15,47 idi. Eksik değer bulunmadı. Tüm sütunları aynı olan 125 satır çıkarıldıktan sonra sınıf oranlarını koruyan iki bölmeyle 7.323 eğitim, 2.441 doğrulama ve 2.441 test oturumu oluşturduk. Eğitimde öğrenilen kodlama ve ölçekleme adımları pipeline içinde tutuldu. İlk model seçiminde satın alma sınıfı için F1 kullandık. Sonraki deneyleri 9.764 geliştirme oturumunda yürüttük.

### İlk model karşılaştırması ve final test

[İkinci defterde](notebooks/02_modelleme.ipynb) Lojistik Regresyon, KNN, SVM, Random Forest ve XGBoost için 17 ayarı doğrulama verisinde karşılaştırdık. Derinliği 8 ve sınıf ağırlığı dengeli olan Random Forest en yüksek doğrulama F1'ını verdi (0,4193). SVM 0,4187 ile yakındı.

Aynı Random Forest ayarına `PageValues` eklenince doğrulama F1'ı 0,4193’ten 0,6176’ya, ROC-AUC 0,7678’den 0,9017’ye çıktı. Değerin tahmin anında hangi işlemlerden hesaplandığı doğrulanamadığı için final modelinde bu alanı kullanmadık.

Random Forest'ı 9.764 geliştirme oturumunda yeniden eğittik ve ayrılan 2.441 test oturumunda bir kez değerlendirdik.

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| 0,6538 | 0,2785 | 0,7618 | 0,6338 | 0,4078 | 0,7770 |

Model 382 satın almanın 291’ini yakaladı ve 754 yanlış alarm verdi. Geliştirme verisindeki beş katlı çapraz doğrulamada ortalama F1 0,4091 ve ROC-AUC 0,7697 idi. Ayrıntılar, ROC eğrileri ve hata matrisi ikinci defterde.


### Karar eşiği deneyi

[Üçüncü defterdeki](notebooks/03_esik_ve_model_dogrulama.ipynb) sonuçlar beş dış katın geliştirme sonuçlarıdır.

- Çoğunluk sınıfı kuralı %84,37 accuracy ile 1.526 satın almanın hiçbirini yakaladı.
- Random Forest, %65 recall hedefiyle seçilen eşiklerde varsayılan karara göre 468 daha az yanlış alarm verdi (2.912 → 2.444). Recall %74,77’den %67,89’a, yakalanan satın alma sayısı 1.141’den 1.036’ya geriledi. Precision %28,17’den %29,79’a çıktı.
- Ağırlıksız XGBoost, F1 için seçilen eşiklerde en yüksek ortalama F1’i elde etti (0,4193). Recall %62,71 oldu. ROC-AUC farkı küçüktü (XGBoost 0,7723, Random Forest 0,7697).
- Ağırlıklı XGBoost, %65 recall hedefiyle ortalama %69,92 recall ve 2.523 yanlış alarm verdi. Daha fazla satın alma yakalanacaksa Random Forest ile bu aday arasındaki tercih yanlış alarm maliyetine bağlı.

Eşik deneyleri demoya taşınmadı. Yeni bir sürüm için bağımsız test skoru raporlamak üzere yeni, görülmemiş veri gerekir.


### Birleşik model deneyi

[Dördüncü defterde](notebooks/04_davranis_ve_birlesik_model.ipynb) toplam sayfa ve süre, ürün sayfası payı, ürün süresi payı ve sayfa başına süre gibi altı özellik değerlendirildi. Beş dış katın her birinde iç doğrulama, %75 Random Forest ve %25 XGBoost ağırlığını seçti. Birleşim geliştirme verisinde AP 0,3817, ROC-AUC 0,7770 ve F1 0,4252 verdi. Aynı deneydeki orijinal Random Forest'a göre 105 daha az yanlış alarm ve 10 daha fazla doğru satın alma tahmini elde edildi. Birleşik sürüm, yeni bağımsız veriyle doğrulanabilecek bir adaydır.


### CatBoost deneyi

[Beşinci defterde](notebooks/05_catboost_asiri_ogrenme.ipynb) CatBoost'un ROC-AUC ortalaması **0,7783**, AP ortalaması **0,3768** oldu. Aynı dış katlarda RF–XGBoost birleşiminin değerleri sırasıyla **0,7770** ve **0,3817**. CatBoost'un eğitim içi ROC-AUC ortalaması yaklaşık **0,8542** olsa da dış katlarda 0,85 hedefine ulaşılmadı. Önceki final test kullanılmadı ve demo modelinin seçimi bu deneyle değiştirilmedi.

### Erken durdurmalı sınıflandırma ve kümeleme

[Altıncı defterde](notebooks/06_ileri_modeller_ve_kumeleme.ipynb) MLP, düzenlileştirilmiş XGBoost ve KMeans uzaklıkları eklenen XGBoost aynı beş dış katta karşılaştırıldı. Erken durdurma iç ROC-AUC'ye göre çalıştı ve 45 iç eğitimin 44'ü tur sınırından önce sona erdi. Dış ROC-AUC/AP sırasıyla MLP için 0,7634/0,3648, XGBoost için 0,7758/0,3731 ve KMeans + XGBoost için 0,7718/0,3642 oldu. KMeans özelliği bu deneyde iki sıralama metriğini de düşürdü. Önceki birleşim 0,7770 ROC-AUC ve 0,3817 AP ile önerilen aday olarak kaldı.

### Özellik önemi ve sade model

[Yedinci defterde](notebooks/07_ozellik_onemi_ve_sade_model.ipynb) Random Forest için permutation importance beş katta ölçüldü. En önemli özellikler `ExitRates`, `ProductRelated_Duration` ve `Month` oldu. `Browser`, `Region`, `Informational_Duration`, `Informational` ve `Weekend` karıştırıldığında ROC-AUC neredeyse değişmedi. `BounceRates`–`ExitRates` korelasyonu 0,90 çıktı.

Aynı beş katta dört özellik seti karşılaştırıldı:

| Özellik seti | Sayı | F1 | ROC-AUC | AP |
| --- | --- | --- | --- | --- |
| Tümü | 16 | 0,4100 | 0,7697 | 0,3707 |
| Teknik kodlar çıkarıldı | 13 | 0,4149 | 0,7744 | 0,3756 |
| **Seçilen set** | **12** | **0,4116** | **0,7737** | **0,3728** |
| En sade | 10 | 0,4105 | 0,7729 | 0,3711 |

`OperatingSystems`, `Browser`, `Region` ve `Weekend` çıkarıldı. Farklar katlar arası standart sapmadan küçük, yani sade model aynı başarıyı daha az özellikle veriyor. Seçim test görülmeden yapıldı. Seçilen model ayrılan testte F1 0,4109, ROC-AUC 0,7777 ve recall %76,70 verdi; 382 satın almanın 293'ünü yakaladı ve 751 yanlış alarm üretti. Test bölümü artık iki model için kullanıldığından küçük farkları kesin üstünlük olarak yorumlamıyoruz.

### Önceki model seçimi ve gerekçesi

*Bu bölüm [son model](#son-model) öncesindeki değerlendirmedir.*


**Sonraki doğrulama için önerilen aday, altı yeni oturum özelliğini kullanan %75 Random Forest + %25 XGBoost birleşimidir.** Dördüncü defterde, aynı eşik seçme kuralıyla ölçülen temel Random Forest'a göre AP **0,3707’den 0,3817’ye**, ROC-AUC **0,7697’den 0,7770’ye** ve F1 **0,4127’den 0,4252’ye** çıktı. Birleşim aynı 9.764 oturumda 105 daha az yanlış alarm verirken 10 daha fazla satın almayı yakaladı. CatBoost'un ROC-AUC avantajı 0,0013 oldu ve AP'si daha düşüktü. Satın almaların seyrek olduğu bu veri setinde, iki sıralama metriği ve hata adetleri birlikte değerlendirildiğinde birleşim daha dengeli bir aday.

Bu kazançlar küçük ve daha önceki model deneylerinde de kullanılan geliştirme verisinde ölçüldü. Önceki demo 07 numaralı defterde seçilen 12 özellikli Random Forest'ı kullanıyordu. 16 özellikli sürümün final testi 02 numaralı defterde, 12 özellikli sürümünki 07 numaralı defterdedir. Bu iki defterde aynı 16 özellikli model için 291 ve 292 yakalama (F1 0,4078 ve 0,4090) raporlanmıştır, fark yeniden eğitim farkından gelir. Birleşik adayın bağımsız performansı için model ve eşik sabitlenip yeni oturumlarda değerlendirilmelidir.
