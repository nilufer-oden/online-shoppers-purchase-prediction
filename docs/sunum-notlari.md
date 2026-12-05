# Sunum ve canlı demo akışı

## 1. Problemi tanıt

“Bir e-ticaret oturumunun satın almayla bitip bitmeyeceğini oturumun özelliklerinden tahmin ediyoruz. Hedef sütunumuz Revenue. Ham veride satın alma oranı %15,47 olduğu için model seçimini F1 skoruna göre yaptık.”

## 2. Veriyi ve yöntemi göster

İlk defterde tekrar eden 125 satırın sayıldığı hücreyi ve sınıf dağılımını aç. Temizlikten sonra 7.323 eğitim, 2.441 doğrulama ve 2.441 test oturumu olduğunu söyle. Stratified ayırma, her bölümde satın alma oranının yaklaşık aynı kalmasını sağlar. Sürelerde log dönüşümü, sayısal alanlarda ölçekleme ve kategorilerde one-hot kodlama uyguladık. Pipeline, veriyle öğrenilen dönüşümleri eğitim verisiyle sınırladı.

## 3. Modeli neden seçtiğini açıkla

Beş model ailesinde 17 ayarı denedik. Doğrulama F1 skoru Random Forest için 0,4193, ikinci sıradaki SVM için 0,4187. Son modelde sınıf ağırlıklarını dengeledik. Ayarlar sabitlendikten sonra %80 geliştirme verisiyle modeli yeniden eğitip ayrılan %20 testte sonuçları ölçtük.

PageValues eklenince aynı modelin doğrulama F1 skoru 0,6176'ya çıktı. Bu sütunun tahmin anında nasıl üretildiği doğrulanamadığı için ana modele almadık.

## 4. Sonucu hata matrisiyle anlat

Testte 382 gerçek satın almanın 291'ini yakaladık ve 91'ini kaçırdık. Satın alma gerçekleşmeyen 754 oturuma da satın alma tahmini verdik. Bu yüzden recall %76,2, precision %27,9. Final F1 skoru 0,4078 ve ROC-AUC 0,7770.

## 5. Canlı demoyu çalıştır

1. Proje klasöründe `python -m streamlit run app.py` komutunu çalıştır.
2. Örnek A'yı seç ve **Tahmini göster** düğmesine bas. Ekranda **Satın almaz** tahmini görünür.
3. Örnek B'ye geç ve aynı düğmeye tekrar bas. Ekranda **Satın alır** tahmini görünür.
4. Örnekte sayfa sayısı gibi bir alanı değiştirip tekrar tahmin al. Tek bir alanın değiştirilmesi sınıfı her zaman değiştirmez.
5. **Model ve final test sonuçları** bölümünü aç. Demo modelinin tahminini tek oturumda, defterdeki test skorlarını çok sayıda ayrılmış oturumda ölçtüğümüzü anlat.

Kapanış cümlesi: “Bu demo oturum özetleriyle çalışıyor. Gerçek zamanlı kullanım için her özelliğin karar anında elde edilebildiğini de doğrulamamız gerekir.”


## Ek soru · Skorları nasıl geliştirdiniz?

“İlk modelin yanlış alarmlarını azaltmak için geliştirme verisinde iç içe çapraz doğrulamayla karar eşiğini araştırdık. Random Forest’ta recall hedefiyle 468 daha az yanlış alarm gördük ve bunun karşılığında 105 daha az satın alma yakaladık. Eşik, sınıfa karar verme noktasını değiştirdiği için ROC-AUC aynı kaldı. XGBoost’un ROC-AUC’si biraz daha yüksekti, ama bu fark tek başına model üstünlüğü göstermek için yeterli değil. Sonuçları üçüncü defterde geliştirme deneyi olarak raporladık.”

Hoca accuracy’yi sorarsa çoğunluk sınıfı referansını göster. Geliştirme verisinde her oturuma «satın almaz» demek %84,37 accuracy sağlıyor ve hiçbir satın almayı yakalamıyor. Geliştirme katlarındaki sayıları modelleme defterindeki final test sayılarından ayrı anlat.

## Ek soru · Sonraki sürüm için hangi modeli seçtiniz?

“İlk Random Forest, ayrılmış final testte ölçtüğümüz ve demoda kullandığımız model. Bir sonraki doğrulama için %75 Random Forest ve %25 XGBoost birleşimini seçtik. Aynı geliştirme oturumlarında temel Random Forest'a göre 105 daha az yanlış alarm verdi ve 10 daha fazla satın almayı yakaladı. CatBoost'un ROC-AUC'si 0,0013 daha yüksek çıktı, fakat birleşimin Average Precision'ı daha iyi. 0,85 dış doğrulama hedefine ulaşmadık.”

[Deneylerin tamamı ve seçim gerekçesi](../README.md#deney-raporu)
