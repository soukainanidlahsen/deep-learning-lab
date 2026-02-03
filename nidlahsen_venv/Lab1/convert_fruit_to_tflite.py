"""
Script de conversion du modèle Fruit Classifier vers TFLite quantifié
"""

import tensorflow as tf
import os

def convert_existing_tflite_to_quantized():
    """
    Comme il n'y a pas de fichier .h5, on doit ré-entraîner le modèle
    puis le convertir en version quantifiée
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 60)
    print("🍎 Conversion du Fruit Classifier vers TFLite Quantifié")
    print("=" * 60)
    
    # Vérifier si le dataset existe
    fruits_dir = os.path.join(script_dir, "fruits")
    if not os.path.exists(fruits_dir):
        print(f"❌ Erreur: Le dossier {fruits_dir} n'existe pas!")
        print("   Téléchargez le dataset fruits d'abord.")
        exit(1)
    
    # Configuration
    img_height, img_width = 32, 32
    batch_size = 20
    
    print("\n📂 Chargement du dataset...")
    
    # Charger les données
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(fruits_dir, "train"),
        image_size=(img_height, img_width),
        batch_size=batch_size
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(fruits_dir, "validation"),
        image_size=(img_height, img_width),
        batch_size=batch_size
    )
    
    print("\n🔧 Construction du modèle...")
    
    # Construire le modèle
    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(3)  # 3 Classes: apple, banana, orange
    ])
    
    model.compile(
        optimizer="adam",
        loss=tf.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    print("\n🏋️ Entraînement du modèle (20 epochs)...")
    
    # Entraîner
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        verbose=1
    )
    
    # ========================================
    # 1. Conversion Standard (Float32)
    # ========================================
    print("\n🔧 Conversion en TFLite (Float32)...")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(script_dir, "fruit_classifier.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size = os.path.getsize(tflite_path) / 1024
    print(f"   ✅ Sauvegardé: {tflite_path}")
    print(f"   📦 Taille: {tflite_size:.1f} KB")
    
    # ========================================
    # 2. Conversion Quantifiée (Int8)
    # ========================================
    print("\n🔧 Conversion en TFLite Quantifié (Int8)...")
    
    converter_quant = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_quant.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model_quant = converter_quant.convert()
    
    tflite_quant_path = os.path.join(script_dir, "fruit_classifier_quant.tflite")
    with open(tflite_quant_path, 'wb') as f:
        f.write(tflite_model_quant)
    
    quant_size = os.path.getsize(tflite_quant_path) / 1024
    print(f"   ✅ Sauvegardé: {tflite_quant_path}")
    print(f"   📦 Taille: {quant_size:.1f} KB")
    print(f"   📉 Réduction: {((tflite_size - quant_size) / tflite_size * 100):.1f}%")
    
    # ========================================
    # Créer le fichier labels.txt
    # ========================================
    labels_path = os.path.join(script_dir, "labels.txt")
    with open(labels_path, 'w') as f:
        f.write("0 apple\n1 banana\n2 orange\n")
    print(f"\n📝 Labels sauvegardés: {labels_path}")
    
    # ========================================
    # Résumé
    # ========================================
    print("\n" + "=" * 60)
    print("✅ CONVERSION TERMINÉE AVEC SUCCÈS!")
    print("=" * 60)
    print(f"\n📁 Fichiers générés:")
    print(f"   1. {tflite_path} ({tflite_size:.1f} KB)")
    print(f"   2. {tflite_quant_path} ({quant_size:.1f} KB) - Recommandé pour mobile")
    print(f"   3. {labels_path}")
    
    print(f"\n📱 Infos du modèle:")
    print(f"   - Input: 32x32x3 (RGB)")
    print(f"   - Normalisation: intégrée (Rescaling 1./255)")
    print(f"   - Output: 3 classes [apple, banana, orange]")


if __name__ == "__main__":
    convert_existing_tflite_to_quantized()
