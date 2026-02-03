"""
Script de conversion du modèle Keras (.h5) vers TensorFlow Lite (.tflite)
Pour utilisation dans une application Flutter/Mobile

Usage:
    python convert_to_tflite.py
"""

import tensorflow as tf
from tf_keras.models import load_model
import numpy as np
import os

def convert_to_tflite(model_path, output_dir="./model"):
    """
    Convertit un modèle Keras .h5 en TensorFlow Lite .tflite
    
    Args:
        model_path: Chemin vers le fichier .h5
        output_dir: Répertoire de sortie
    """
    print("=" * 60)
    print("🔄 Conversion du modèle vers TensorFlow Lite")
    print("=" * 60)
    
    # Charger le modèle Keras
    print(f"\n📂 Chargement du modèle: {model_path}")
    model = load_model(model_path)
    
    # Afficher les informations du modèle
    print(f"\n📊 Informations du modèle:")
    print(f"   - Input shape: {model.input_shape}")
    print(f"   - Output shape: {model.output_shape}")
    print(f"   - Nombre de paramètres: {model.count_params():,}")
    
    # ========================================
    # 1. Conversion Standard (Float32)
    # ========================================
    print(f"\n🔧 Conversion en TFLite (Float32)...")
    
    # Créer le convertisseur
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Convertir
    tflite_model = converter.convert()
    
    # Sauvegarder le modèle
    tflite_path = os.path.join(output_dir, "pneumonia_classifier.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"   ✅ Sauvegardé: {tflite_path}")
    print(f"   📦 Taille: {tflite_size:.2f} MB")
    
    # ========================================
    # 2. Conversion Quantifiée (Int8) - Plus petit
    # ========================================
    print(f"\n🔧 Conversion en TFLite Quantifié (Int8)...")
    
    converter_quant = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_quant.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Quantification dynamique (ne nécessite pas de données de calibration)
    tflite_model_quant = converter_quant.convert()
    
    # Sauvegarder le modèle quantifié
    tflite_quant_path = os.path.join(output_dir, "pneumonia_classifier_quant.tflite")
    with open(tflite_quant_path, 'wb') as f:
        f.write(tflite_model_quant)
    
    quant_size = os.path.getsize(tflite_quant_path) / (1024 * 1024)
    print(f"   ✅ Sauvegardé: {tflite_quant_path}")
    print(f"   📦 Taille: {quant_size:.2f} MB")
    print(f"   📉 Réduction: {((tflite_size - quant_size) / tflite_size * 100):.1f}%")
    
    # ========================================
    # 3. Vérification du modèle converti
    # ========================================
    print(f"\n🧪 Vérification du modèle TFLite...")
    
    # Charger et tester le modèle TFLite
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\n📊 Détails du modèle TFLite:")
    print(f"   Input:")
    print(f"     - Shape: {input_details[0]['shape']}")
    print(f"     - Type: {input_details[0]['dtype']}")
    print(f"   Output:")
    print(f"     - Shape: {output_details[0]['shape']}")
    print(f"     - Type: {output_details[0]['dtype']}")
    
    # Test avec une image aléatoire
    test_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
    test_input = (test_input - 0.5) * 2  # Normaliser comme dans util.py
    
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    
    print(f"\n   ✅ Test réussi!")
    print(f"   Output shape: {output.shape}")
    print(f"   Sample output: {output[0]}")
    
    # ========================================
    # Résumé
    # ========================================
    print("\n" + "=" * 60)
    print("✅ CONVERSION TERMINÉE AVEC SUCCÈS!")
    print("=" * 60)
    print(f"\n📁 Fichiers générés:")
    print(f"   1. {tflite_path} ({tflite_size:.2f} MB) - Version standard")
    print(f"   2. {tflite_quant_path} ({quant_size:.2f} MB) - Version optimisée")
    
    print(f"\n📱 Pour Flutter, utilisez le package 'tflite_flutter':")
    print(f"   flutter pub add tflite_flutter")
    print(f"\n📋 Copiez ces fichiers dans votre projet Flutter:")
    print(f"   assets/models/pneumonia_classifier.tflite")
    print(f"   assets/models/labels.txt")
    
    return tflite_path, tflite_quant_path


def create_flutter_helper():
    """
    Génère un exemple de code Dart pour utiliser le modèle dans Flutter
    """
    flutter_code = '''
// ========================================
// Flutter - Exemple d'utilisation du modèle TFLite
// ========================================
// 
// 1. Ajoutez les dépendances dans pubspec.yaml:
//    dependencies:
//      tflite_flutter: ^0.10.4
//      image: ^4.0.17
//
// 2. Ajoutez les assets:
//    flutter:
//      assets:
//        - assets/models/pneumonia_classifier.tflite
//        - assets/models/labels.txt
//
// 3. Utilisez ce code:

import 'dart:io';
import 'dart:typed_data';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

class PneumoniaClassifier {
  late Interpreter _interpreter;
  final List<String> _labels = ['PNEUMONIA', 'NORMAL'];
  
  // Dimensions d'entrée du modèle
  static const int inputSize = 224;
  
  Future<void> loadModel() async {
    // Charger le modèle TFLite
    _interpreter = await Interpreter.fromAsset('models/pneumonia_classifier.tflite');
    print('Modèle chargé avec succès!');
  }
  
  /// Prétraitement de l'image
  Float32List preprocessImage(File imageFile) {
    // Lire et décoder l'image
    final bytes = imageFile.readAsBytesSync();
    final image = img.decodeImage(bytes);
    
    if (image == null) {
      throw Exception('Impossible de décoder l\\'image');
    }
    
    // Redimensionner à 224x224
    final resizedImage = img.copyResize(
      image,
      width: inputSize,
      height: inputSize,
      interpolation: img.Interpolation.linear,
    );
    
    // Convertir en Float32List avec normalisation
    // Normalisation: (pixel / 127.5) - 1 => valeurs entre -1 et 1
    final Float32List input = Float32List(1 * inputSize * inputSize * 3);
    int pixelIndex = 0;
    
    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = resizedImage.getPixel(x, y);
        input[pixelIndex++] = (pixel.r / 127.5) - 1;
        input[pixelIndex++] = (pixel.g / 127.5) - 1;
        input[pixelIndex++] = (pixel.b / 127.5) - 1;
      }
    }
    
    return input;
  }
  
  /// Classifier une image
  Future<Map<String, dynamic>> classify(File imageFile) async {
    // Prétraiter l'image
    final input = preprocessImage(imageFile);
    
    // Reshape pour le modèle [1, 224, 224, 3]
    final inputTensor = input.reshape([1, inputSize, inputSize, 3]);
    
    // Préparer le tensor de sortie [1, 2]
    final output = List.filled(1 * 2, 0.0).reshape([1, 2]);
    
    // Exécuter l'inférence
    _interpreter.run(inputTensor, output);
    
    // Trouver la classe avec la plus haute probabilité
    final List<double> probabilities = output[0].cast<double>();
    int maxIndex = 0;
    double maxProb = probabilities[0];
    
    for (int i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > maxProb) {
        maxProb = probabilities[i];
        maxIndex = i;
      }
    }
    
    return {
      'className': _labels[maxIndex],
      'confidence': maxProb,
      'probabilities': {
        'PNEUMONIA': probabilities[0],
        'NORMAL': probabilities[1],
      },
    };
  }
  
  void dispose() {
    _interpreter.close();
  }
}

// ========================================
// Exemple d'utilisation dans un Widget
// ========================================
/*
class PneumoniaScreen extends StatefulWidget {
  @override
  _PneumoniaScreenState createState() => _PneumoniaScreenState();
}

class _PneumoniaScreenState extends State<PneumoniaScreen> {
  final PneumoniaClassifier _classifier = PneumoniaClassifier();
  String _result = '';
  double _confidence = 0.0;
  
  @override
  void initState() {
    super.initState();
    _classifier.loadModel();
  }
  
  Future<void> _analyzeImage(File image) async {
    final result = await _classifier.classify(image);
    setState(() {
      _result = result['className'];
      _confidence = result['confidence'];
    });
  }
  
  @override
  void dispose() {
    _classifier.dispose();
    super.dispose();
  }
  
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text('Détection Pneumonie')),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Text('Résultat: $_result'),
            Text('Confiance: ${(_confidence * 100).toStringAsFixed(1)}%'),
            ElevatedButton(
              onPressed: () {
                // Votre logique pour sélectionner une image
              },
              child: Text('Analyser une image'),
            ),
          ],
        ),
      ),
    );
  }
}
*/
'''
    
    return flutter_code


if __name__ == "__main__":
    # Obtenir le répertoire du script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Chemin du modèle (absolu)
    model_path = os.path.join(script_dir, "model", "pneumonia_classifier.h5")
    
    # Vérifier que le fichier existe
    if not os.path.exists(model_path):
        print(f"❌ Erreur: Le fichier {model_path} n'existe pas!")
        exit(1)
    
    # Répertoire de sortie (absolu)
    output_dir = os.path.join(script_dir, "model")
    
    # Convertir le modèle
    tflite_path, tflite_quant_path = convert_to_tflite(model_path, output_dir)
    
    # Sauvegarder l'exemple de code Flutter
    flutter_code = create_flutter_helper()
    flutter_code_path = os.path.join(output_dir, "flutter_classifier_example.dart")
    
    with open(flutter_code_path, 'w', encoding='utf-8') as f:
        f.write(flutter_code)
    
    print(f"\n📝 Exemple de code Flutter sauvegardé: {flutter_code_path}")
    print("\n🎉 Vous pouvez maintenant utiliser ce modèle dans votre application Flutter!")
