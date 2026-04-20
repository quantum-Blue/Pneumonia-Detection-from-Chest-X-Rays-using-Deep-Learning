# Pneumonia Detection from Chest X-Rays using Deep Learning

![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow%20%2F%20Keras-orange)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-green)

## 📌 Proje Hakkında
Bu proje, derin öğrenme ve bilgisayarlı görü (Computer Vision) teknikleri kullanılarak, akciğer röntgen (X-Ray) görüntülerinden **Zatürre (Pneumonia)** hastalığının otomatik olarak tespit edilmesini amaçlamaktadır. 

Tıbbi teşhis süreçlerinde asıl tehlike False Negative (Hasta birine sağlıklı demek) vakalarıdır. Bu nedenle proje, standart "Accuracy" (Doğruluk) metriğinin ötesine geçerek medikal standartlara uygun şekilde **Recall (Duyarlılık), Precision ve F1-Score** metriklerinin optimizasyonuna odaklanmaktadır.

## 🚀 Öne Çıkan Mühendislik Özellikleri (Key Features)

* **İleri Düzey Model Mimarileri:** Sadece Sequential (Sıralı) API değil, derin ağlarda bilgi kaybını (Vanishing Gradient) önlemek için Keras Functional API kullanılarak **Skip Connections (Atlamalı Bağlantılar)** sıfırdan inşa edilmiştir.
* **Sınıf Dengesizliği Yönetimi (Class Imbalance):** Tıbbi verilerdeki asimetrik dağılımı (Çok sayıda Pneumonia, az sayıda Normal görüntü) dengelemek için `scikit-learn` üzerinden **Class Weights (Sınıf Ağırlıkları)** hesaplanmış ve eğitim sürecine entegre edilmiştir.
* **Dinamik Öğrenme Oranı Stratejisi:** İdeal başlangıç öğrenme oranını logaritmik olarak tespit eden özel bir **Learning Rate Finder (LR Finder)** Keras Callback sınıfı olarak sıfırdan yazılmıştır.
* **Modüler ve Ölçeklenebilir Yapı:** Veri işleme, model inşası ve eğitim süreçleri ayrı Python modüllerine bölünmüş, tüm hiperparametreler tek bir merkezi `config.yaml` dosyasından yönetilebilir hale getirilmiştir.
* **Experiment Tracking (Deney Takibi):** Modellerin performansları (Loss, Accuracy, F1-Score) ve karmaşıklık matrisleri (Confusion Matrix) her eğitim sonrasında `outputs/` klasörüne otomatik olarak JSON ve PNG formatlarında loglanmaktadır.

## 🧠 Karşılaştırmalı Model Analizi
Proje kapsamında önceden eğitilmiş (pre-trained) modeller kullanılmamış; mimarilerin davranışlarını gözlemlemek amacıyla **4 farklı sinir ağı sıfırdan tasarlanıp kıyaslanmıştır:**

1. **Custom CNN:** Modern regularizasyon (Batch Normalization, MaxPooling) teknikleri içeren, bu probleme özel tasarlanmış 3 bloklu özgün evrişimli sinir ağı.
2. **LeNet-5:** Geleneksel CNN mimarisi. Modern problemlerde klasik yöntemlerin performans sınırlarını test etmek için kullanılmıştır.
3. **Deep MLP (Sadece Dense Katmanlar):** Görüntünün uzamsal yapısının (spatial information) kaybının model başarısını nasıl dramatik şekilde düşürdüğünü ve aşırı öğrenmeye (overfitting) nasıl yol açtığını kanıtlamak için tasarlanmıştır. Yüksek Dropout (%70) oranlarıyla regüle edilmiştir.
4. **Mini-ResNet:** Derin ağlardaki gradyan kaybolması sorununu çözmek için Residual Bloklar (Skip Connections) içeren gelişmiş mimari.

## 📂 Proje Klasör Yapısı 

```text
├── data/                   # Veri seti klasörü (train, val, test) - GitHub'a yüklenmez
├── configs/                
│   └── config.yaml         # Hiperparametre ve model ayarları
├── src/                    
│   ├── data_loader.py      # Veri yükleme ve Data Augmentation
│   ├── models.py           # Keras ile tasarlanmış 4 farklı sinir ağı mimarisi
│   ├── utils.py            # Özel LR Finder, Loglama ve Grafik çizim fonksiyonları
│   └── main_train.ipynb    # Ana eğitim ve değerlendirme dosyası
├── outputs/                # Deney çıktıları (Grafikler, JSON logları, Model ağırlıkları)
├── requirements.txt        # Proje bağımlılıkları
├── .gitignore              # Git izleme dışı tutulan büyük dosyalar
└── README.md

## 🛠️ Kurulum ve Kullanım
1. Depoyu Klonlayın ve Bağımlılıkları Yükleyin:
Terminalinizi açın ve projeyi yerel bilgisayarınıza klonlayarak gerekli kütüphaneleri (tercihen temiz bir virtual environment içinde) kurun:

git clone [https://github.com/quantum-Blue/Pneumonia-Detection-DL.git](https://github.com/quantum-Blue/Pneumonia-Detection-DL.git)
cd Pneumonia-Detection-DL
pip install -r requirements.txt

2. Veri Setinin Hazırlanması:
Kaggle üzerinde bulunan Chest X-Ray Images (Pneumonia) veri setini indirin. İndirdiğiniz arşiv dosyasını dizine çıkartın ve proje kök dizininde yer alan data/ klasörünün içine yerleştirin (data/train, data/test, data/val olacak şekilde).

3. Konfigürasyon ve Eğitim:

configs/config.yaml dosyasını açarak eğitmek istediğiniz model tipini (custom_cnn, lenet5, mlp veya mini_resnet) belirleyin. Batch size, epoch ve dropout gibi hiperparametreleri bu dosyadan dilediğiniz gibi güncelleyebilirsiniz.

src/main_train.ipynb dosyasını Jupyter Notebook veya VS Code üzerinden açın. İlgili hücredeki EXPERIMENT_NAME değişkenini güncelleyin ve tüm hücreleri çalıştırın.

## 📊 Değerlendirme ve Sonuçlar
Modeller Binary Cross-Entropy kayıp fonksiyonu ile eğitilmiş ve başarıları birbiriyle kıyaslanmıştır. Validation Loss (Doğrulama Kaybı) değerinin durağanlaşması durumuna karşı ReduceLROnPlateau kullanılmış, modelin aşırı ezberlemesini önlemek için Early Stopping ile en iyi ağırlıklar otomatik olarak kaydedilmiştir.

Detaylı performans analizleri (Confusion Matrix görselleri ve Test F1-Score çıktıları) projenin outputs/ klasöründe yer almaktadır.

## 📜 Lisans
Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için LICENSE dosyasına bakabilirsiniz.