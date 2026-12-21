# Sunum ve canlı demo akışı

Rakamların kaynağı: [README · Son model](../README.md#son-model) ve `models/metrics.json`. "Önceki model" diye işaretlenen bulgular, son modelden önceki Random Forest'la (150 ağaç, derinlik 8, sınıf ağırlıklı, eşik %50) yapılmış incelemelerdir; son modelin sonuçlarıyla karıştırma.

## 1. Problemi tanıt

“Bitmiş bir e-ticaret ziyaretinin satın almayla bitip bitmediğini, ziyaretin özetinden sınıflandırıyoruz. Hedef sütunumuz Revenue. Veri ziyaret bittikten sonraki özetlerden oluştuğu için bu, ziyaret sürerken yapılan bir tahmin değil.”

Ham veride satın alma oranı %15,47. Herkese “almaz” diyen bir kural %84,4 accuracy alır ama hiçbir alıcıyı bulmaz. Bu yüzden accuracy yerine ROC-AUC, F1, precision ve recall kullanıyoruz.

## 2. Veriyi ve yöntemi göster

İlk defterde tekrar eden 125 satırın sayıldığı hücreyi ve sınıf dağılımını aç. Tekrarlar bölmeden önce atıldı; %80 geliştirme, %20 test (stratified). Sürelerde log dönüşümü, sayısal alanlarda ölçekleme, kategorilerde one-hot kodlama var. Hepsi pipeline içinde, yani yalnızca eğitim verisinden öğreniliyor.

## 3. Modeli nasıl seçtik?

- Lojistik regresyon, Random Forest ve XGBoost'u aynı 12 özellik ve aynı 5 katla GridSearchCV ile denedik. **Seçim ölçüsü ROC-AUC.** (F1 yalnızca karar eşiğini seçerken kullanıldı.)
- XGBoost 0,777, en iyi Random Forest 0,776, lojistik regresyon 0,749. Fark çok küçük olduğu için anlatması daha kolay olan Random Forest'ı tuttuk. Bu bir tercih, ölçümle kanıtlanmış bir üstünlük değil.
- Ağaç sayısını 25'ten 200'e çıkarmak yalnızca yaklaşık 0,01 kazandırdı, bu yüzden **100 ağaçta sabitledik**. Derinlik daha etkiliydi: 3 → 0,751, 8 → 0,774, **12 → 0,774**. Kullandığımız ayarın CV skoru 0,7744.
- Karşılaştırma yalnızca denediğimiz ayarlar içinde geçerli; örneğin XGBoost'un öğrenme hızını değiştirmedik.

## 4. Kalibrasyon ve eşik

- Önceki modelde sınıf ağırlığı yüzdeleri şişiriyordu (önceki model: ortalama tahmin %41,5, gerçek oran %15,6). Sınıf ağırlığını kaldırıp isotonic kalibrasyon ekledik.
- Son modelin kalibrasyon grafiğini göster (`docs/kalibrasyon-son-model.png`): %10–20 denen 693 ziyaretin %14,7'si, %20–30 denen 445 ziyaretin %26,5'i satın almış. %60'ın üstünde çok az ziyaret var, orası güvenilir değil.
- Eşik: geliştirme verisinde F1'i en iyi yapan değer, **%20**. F1 kaçırılan alıcıyla yanlış alarmı eşit sayar; gerçek bir işte bu, maliyete göre değişir.

## 5. Sonucu hata matrisiyle anlat

Testte 382 gerçek alıcının 251'ini yakaladık, 131'ini kaçırdık; 523 yanlış alarm verdik. ROC-AUC 0,782, F1 0,434, precision %32,4, recall %65,7.

Önceki modelle karşılaştırırken **“daha iyi model” deme, takas olarak anlat**: ROC-AUC farkı (0,778 → 0,782) gürültü düzeyinde. Son model 228 daha az yanlış alarm veriyor, karşılığında 42 alıcıyı daha kaçırıyor.

Dürüstlük notu: Bu test verisi geliştirme sırasında birkaç kez incelendi. Kod seçimlerde test verisini kullanmıyor, ama sonuç tamamen bağımsız bir ölçüm sayılmamalı.

## 6. Bulgular ve sınırlar (önceki modelle yapılan incelemeler)

- **Özellik önemi (önceki model):** Ürün sayfası süresi, çıkış oranı ve ay en etkili; bilgi sayfalarının katkısı neredeyse yok.
- **Ağaçların birlikte yanılması (önceki model):** Bazı ziyaretlerde ağaçların neredeyse hepsi birlikte yanılıyor. Bunu “veride bilgi yok” diye değil, **“kullandığımız sütunlarda bu ziyaretçileri ayıracak bilgi yok”** diye anlat. Modelin ayarları da bunda rol oynayabilir.
- **Ayşe–Mehmet (önceki model):** Yanlış alarmlar, alıcılarla benzer sayıda sayfaya bakıp benzer süre geçirmiş. Uzun gezinti ilgiyi gösteriyor ama satın almayı göstermiyor. Bu bir yorum, kanıtlanmış bir neden değil.
- **Zamana göre test (önceki model):** Şubat–Ekim ile eğitip Kasım–Aralık'ta test edince ROC-AUC 0,78'den 0,70'e düşüyor. Mevsim, alıcı oranı ve eğitimde görülmeyen aylar birlikte değiştiği için düşüşün tek bir sebebi söylenemez.
- **PageValues:** Eklenince ROC-AUC 0,93'e çıkıyor. Değer aynı ziyaretin satın alma işleminden etkilenmiş olabilir; bu **güçlü bir sızıntı riski**, ama veri setinde nasıl hesaplandığı belgelenmediği için kanıtlanamıyor. Bu yüzden ana modelde yok.
- **Veri setinin eksikleri:** Tıklama sırası, ürün, fiyat, sepet ve geçmiş alışveriş bilgisi yok. Ziyaret sürerken tahmin için her olayı ayrı tutan, zaman sıralı bir veri (ör. REES46) ve yalnızca tahmin anından önceki bilgilerle hesaplanan özellikler gerekir.

## 7. Canlı demoyu çalıştır

1. Proje klasöründe `python -m streamlit run app.py` komutunu çalıştır.
2. **Örnek A · düşük ihtimal**'i seçip **Tahmini göster**'e bas: olasılık düşük, karar “Eşiğin altında”.
3. **Örnek B · yüksek ihtimal**'e geç: karar “Öncelikli ziyaretçi (eşiğin üzerinde)”. Örnekler modelin eğitimde görmediği test verisinden, en düşük ve en yüksek skorlu ziyaretler arasından seçildi; tipik ziyaretler değil.
4. Ürün sayfası süresini ya da çıkış oranını değiştirip tekrar tahmin al.
5. Sayfa sayısını 0 yapıp süre gir: uygulama bu tutarsız girdiyi reddeder.
6. **Model ve test sonuçları** bölümünü aç.

Vurgu: “%20 eşik, öncelikli işaretlenen ziyaretçilerin çoğunun yine de satın almadığı anlamına gelir. Bu bir alarm eşiği, ‘bu kişi alacak’ demek değil.”

## Ek soru · Neden accuracy yok?

“Son modelin accuracy'si %73,2. Herkese ‘almaz’ diyen kural %84,4 alıyor ama hiçbir alıcıyı bulmuyor. Dengesiz veride accuracy yanıltıcı.”

## Ek soru · Neden XGBoost değil?

“Aramada XGBoost 0,777, Random Forest 0,776 aldı. Bu fark ölçüm gürültüsü kadar küçük. Projenin anlatımı ve demo Random Forest üzerine kurulu olduğu için onu tuttuk.”

## Ek soru · Neden bazı özellikleri çıkardınız?

“İşletim sistemi, tarayıcı ve bölge anlamı açıklanmayan numaralı kodlar; hafta sonu bilgisi de katkı sağlamadı. Bu dördünü çıkarınca çapraz doğrulamada skor düşmedi. Seçimi 07 numaralı defterde geliştirme verisinde yaptık.”
