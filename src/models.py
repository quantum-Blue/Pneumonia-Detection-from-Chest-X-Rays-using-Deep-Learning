import tensorflow as tf
from tensorflow.keras import layers, models

def build_custom_cnn(input_shape, dropout_rate=0.5):
    """
    Tamamen kendimiz belirlediğimiz katmanlar ve nöron sayılarıyla
    sıfırdan oluşturduğumuz CNN mimarisi.
    """
    model = models.Sequential()

    # 1. Evrişim Bloğu
    model.add(layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape))
    model.add(layers.Activation('relu')) # Aktivasyon fonksiyonumuz
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 2. Evrişim Bloğu (Filtre sayısını artırıyoruz)
    model.add(layers.Conv2D(64, (3, 3), padding='same'))
    model.add(layers.Activation('relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # 3. Evrişim Bloğu
    model.add(layers.Conv2D(128, (3, 3), padding='same'))
    model.add(layers.Activation('relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))

    # Düzleştirme (Flatten) - CNN'den standart sinir ağına geçiş
    model.add(layers.Flatten())

    # Tam Bağlantılı (Dense) Katmanlar
    model.add(layers.Dense(256))
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(dropout_rate)) # Aşırı öğrenmeyi engellemek için

    # Çıkış Katmanı (2 sınıfımız var, ikili sınıflandırma için Sigmoid kullanıyoruz)
    model.add(layers.Dense(1))
    model.add(layers.Activation('sigmoid'))

    return model

def build_lenet5(input_shape):
    """
    Literatür Modeli: LeNet-5 (Geleneksel CNN Mimarisi)
    Modern problemlerde geleneksel bir mimarinin performansını test etmek için.
    """
    model = models.Sequential()
    
    # 1. Evrişim ve Ortalama Ortaklama (Average Pooling)
    model.add(layers.Conv2D(6, (5, 5), activation='tanh', input_shape=input_shape))
    model.add(layers.AveragePooling2D((2, 2)))
    
    # 2. Evrişim ve Ortalama Ortaklama
    model.add(layers.Conv2D(16, (5, 5), activation='tanh'))
    model.add(layers.AveragePooling2D((2, 2)))
    
    model.add(layers.Flatten())
    
    # Tam Bağlantılı Katmanlar
    model.add(layers.Dense(120, activation='tanh'))
    model.add(layers.Dense(84, activation='tanh'))
    
    # Çıkış (İkili sınıflandırma olduğu için Sigmoid)
    model.add(layers.Dense(1, activation='sigmoid'))
    
    return model

def build_mlp(input_shape, dropout_rate=0.5):
    """
    Derin Yapay Sinir Ağı (Evrişim Katmanı Yoktur)
    Görüntünün uzamsal yapısını bozarak sadece Dense katmanlarla eğitmenin
    başarıyı nasıl düşürdüğünü kanıtlamak için tasarlanmıştır.
    """
    model = models.Sequential()
    
    model.add(layers.Flatten(input_shape=input_shape))
    
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Dense(1, activation='sigmoid'))
    
    return model

# 4. Train icin asagidaki fonksiyon eklendi (extra)

def build_mini_resnet(input_shape, dropout_rate=0.5):
    """
    Keras Functional API ve Skip Connection (Atlamalı Bağlantı) kullanılarak
    sıfırdan yazılmış gelişmiş bir Mini-ResNet mimarisi.
    Derin ağlarda bilgi kaybını önlemek için tasarlanmıştır.
    """
    # Girdi Katmanı
    inputs = layers.Input(shape=input_shape)
    
    # Başlangıç Evrişimi
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # --- RESIDUAL (ARTIK) BLOK BAŞLANGICI ---
    # Mevcut veriyi bir kenarda tutuyoruz (Kestirme yol için)
    residual = x 
    
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    # Kestirme yolu (residual) ana yola ekliyoruz! (İşte ResNet'in sihri)
    x = layers.Add()([x, residual])
    x = layers.Activation('relu')(x)
    # --- RESIDUAL BLOK BİTİŞİ ---
    
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    return models.Model(inputs=inputs, outputs=outputs)