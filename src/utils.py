import matplotlib.pyplot as plt
import json
import os
import math
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
import numpy as np
import tensorflow as tf

def plot_training_history(history, save_dir):
    """Eğitim sürecindeki Loss ve Accuracy grafiklerini çizer ve kaydeder."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy Grafiği
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'b-', label='Training Accuracy')
    plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss Grafiği
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'b-', label='Training Loss')
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    # Grafiği outputs klasörüne kaydet
    plt.savefig(os.path.join(save_dir, 'training_history.png'))
    plt.show()

def evaluate_and_plot_confusion_matrix(model, test_generator, save_dir):
    """Test verisi üzerinden tahminler yapar, F1-Score hesaplar ve matrisi çizer."""
    # Gerçek etiketleri al
    y_true = test_generator.classes
    
    # Tahminleri yap (Sigmoid olduğu için 0-1 arası olasılık döner)
    predictions = model.predict(test_generator)
    
    # 0.5 eşik değerine göre 0 veya 1 sınıfına çevir
    y_pred = (predictions > 0.5).astype(int).flatten()
    
    # F1-Score Hesapla
    f1 = f1_score(y_true, y_pred)
    print(f"Test F1-Score: {f1:.4f}")
    
    # Confusion Matrix Hesapla ve Çiz
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Pneumonia'])
    
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.show()
    
    return f1

def save_experiment_log(config, test_metrics, save_dir):
    """Deneyde kullanılan hiperparametreleri ve test sonuçlarını kaydeder."""
    log_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config_used": config,
        "test_results": test_metrics
    }
    
    log_file = os.path.join(save_dir, 'experiment_log.json')
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=4)
    print(f"Deney logları {log_file} adresine kaydedildi.")

class LRFinder(tf.keras.callbacks.Callback):
    """
    Her batch (küme) adımında Learning Rate'i eksponansiyel olarak artırarak 
    optimum öğrenme oranını bulmaya yarayan özel Keras aracı.
    """
    def __init__(self, start_lr=1e-6, end_lr=1.0, steps=100):
        super().__init__()
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.steps = steps
        self.factor = (end_lr / start_lr) ** (1 / steps)
        self.lrs = []
        self.losses = []
        self.best_loss = 1e9
        self.step_num = 0

    def on_train_batch_begin(self, batch, logs=None):
        # Her batch başlangıcında LR'yi hesapla ve modele zorla
        lr = self.start_lr * (self.factor ** self.step_num)
        tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)
        self.lrs.append(lr)
        self.step_num += 1

    def on_train_batch_end(self, batch, logs=None):
        # Kaybı (loss) kaydet, eğer loss patlarsa eğitimi hemen durdur
        loss = logs.get('loss')
        self.losses.append(loss)
        if math.isnan(loss) or loss > self.best_loss * 4:
            self.model.stop_training = True
        if loss < self.best_loss:
            self.best_loss = loss

    def plot_loss(self, save_dir=None):
        """Loss ve Learning Rate ilişkisinin grafiğini çizer."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.lrs, self.losses, lw=2, color='darkred')
        plt.xscale("log") # Logaritmik eksen
        plt.xlabel("Learning Rate (Log Scale)")
        plt.ylabel("Loss")
        plt.title("Learning Rate Finder: Optimum LR'yi Bulmak")
        plt.grid(True, which="both", ls="-", alpha=0.5)
        if save_dir:
            plt.savefig(os.path.join(save_dir, 'lr_finder_plot.png'))
        plt.show()

# 1 ve 2. train islemleri alttaki kod uzerinden oldu

# import matplotlib.pyplot as plt
# import json
# import os
# from datetime import datetime
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score
# import numpy as np

# def plot_training_history(history, save_dir):
#     """Eğitim sürecindeki Loss ve Accuracy grafiklerini çizer ve kaydeder."""
#     acc = history.history['accuracy']
#     val_acc = history.history['val_accuracy']
#     loss = history.history['loss']
#     val_loss = history.history['val_loss']
#     epochs = range(1, len(acc) + 1)

#     plt.figure(figsize=(12, 5))

#     # Accuracy Grafiği
#     plt.subplot(1, 2, 1)
#     plt.plot(epochs, acc, 'b-', label='Training Accuracy')
#     plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy')
#     plt.title('Training and Validation Accuracy')
#     plt.xlabel('Epochs')
#     plt.ylabel('Accuracy')
#     plt.legend()

#     # Loss Grafiği
#     plt.subplot(1, 2, 2)
#     plt.plot(epochs, loss, 'b-', label='Training Loss')
#     plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
#     plt.title('Training and Validation Loss')
#     plt.xlabel('Epochs')
#     plt.ylabel('Loss')
#     plt.legend()

#     plt.tight_layout()
#     # Grafiği outputs klasörüne kaydet
#     plt.savefig(os.path.join(save_dir, 'training_history.png'))
#     plt.show()

# def evaluate_and_plot_confusion_matrix(model, test_generator, save_dir):
#     """Test verisi üzerinden tahminler yapar, F1-Score hesaplar ve matrisi çizer."""
#     # Gerçek etiketleri al
#     y_true = test_generator.classes
    
#     # Tahminleri yap (Sigmoid olduğu için 0-1 arası olasılık döner)
#     predictions = model.predict(test_generator)
    
#     # 0.5 eşik değerine göre 0 veya 1 sınıfına çevir
#     y_pred = (predictions > 0.5).astype(int).flatten()
    
#     # F1-Score Hesapla
#     f1 = f1_score(y_true, y_pred)
#     print(f"Test F1-Score: {f1:.4f}")
    
#     # Confusion Matrix Hesapla ve Çiz
#     cm = confusion_matrix(y_true, y_pred)
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Pneumonia'])
    
#     plt.figure(figsize=(8, 6))
#     disp.plot(cmap=plt.cm.Blues, values_format='d')
#     plt.title('Confusion Matrix')
#     plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
#     plt.show()
    
#     return f1

# def save_experiment_log(config, test_metrics, save_dir):
#     """Deneyde kullanılan hiperparametreleri ve test sonuçlarını kaydeder."""
#     log_data = {
#         "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
#         "config_used": config,
#         "test_results": test_metrics
#     }
    
#     log_file = os.path.join(save_dir, 'experiment_log.json')
#     with open(log_file, 'w') as f:
#         json.dump(log_data, f, indent=4)
#     print(f"Deney logları {log_file} adresine kaydedildi.")