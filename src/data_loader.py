import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def load_data(data_dir, img_width, img_height, batch_size):
    """
    Görüntüleri klasörden okur, train, val ve test verisetlerini oluşturur.
    Data Augmentation (Veri çoğaltma) işlemi sadece train setine uygulanır.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    # Train verisi için Data Augmentation (Veri Çoğaltma)
    train_datagen = ImageDataGenerator(
        rescale=1./255,             # Pikselleri 0-1 arasına normalize et
        rotation_range=15,          # 15 dereceye kadar rastgele döndür
        zoom_range=0.2,             # %20'ye kadar rastgele yakınlaştır
        width_shift_range=0.1,      # Yatayda %10 kaydır
        height_shift_range=0.1,     # Dikeyde %10 kaydır
        horizontal_flip=True        # Yatayda rastgele çevir
    )

    # Validation ve Test verilerinde OYNAMA YAPILMAZ, sadece normalize edilir!
    test_val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='binary' # 2 sınıfımız var: Normal (0) ve Pneumonia (1)
    )

    val_generator = test_val_datagen.flow_from_directory(
        val_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='binary'
    )

    test_generator = test_val_datagen.flow_from_directory(
        test_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False # Test verisi değerlendirilirken karıştırılmaz
    )

    return train_generator, val_generator, test_generator