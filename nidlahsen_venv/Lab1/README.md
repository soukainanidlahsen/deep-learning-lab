# 🧠 Lab1 - Deep Learning Fundamentals - Documentation

## Vue d'ensemble

Lab1 couvre les **fondamentaux du Deep Learning** avec 4 types de réseaux de neurones :

| Type | Fichier | Dataset | Objectif |
|------|---------|---------|----------|
| **ANN** | Lab_ANN.py | Fashion MNIST | Classification vêtements |
| **CNN** | Lab_cnn_Bousmah.py | Fruits | Classification images |
| **RNN/LSTM** | Lab_RNN.py, Lab_lstm.py | TATA Stock | Prédiction séries temporelles |

---

## Structure commune (4 étapes)

Tous les labs suivent la même structure :

```python
# Step 1: Dataset - Chargement et prétraitement
# Step 2: Model - Définition de l'architecture
# Step 3: Train - Entraînement
# Step 4: Test - Évaluation et prédiction
```

---

## 1. ANN - Artificial Neural Network

### Objectif
Classifier des images de vêtements (10 catégories) depuis le dataset **Fashion MNIST**.

### Dataset
```python
fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
```
- **60,000** images d'entraînement
- **10,000** images de test
- Taille : **28×28** pixels, niveaux de gris

### Classes
```python
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
```

### Normalisation
```python
train_images = train_images / 255.0  # Valeurs entre 0 et 1
test_images = test_images / 255.0
```

### Architecture du modèle
```python
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),  # 784 neurones
    tf.keras.layers.Dense(128, activation='relu'),   # Couche cachée
    tf.keras.layers.Dense(10)                        # 10 classes
])
```

### Compilation
```python
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)
```

### Couches clés
| Couche | Description |
|--------|-------------|
| `Flatten` | Aplatit l'image 28×28 → vecteur 784 |
| `Dense(128, relu)` | Couche fully-connected avec ReLU |
| `Dense(10)` | Sortie logits (10 classes) |
| `Softmax` | Convertit logits → probabilités |

---

## 2. CNN - Convolutional Neural Network

### Objectif
Classifier des images de fruits (pomme, banane, orange).

### Dataset
```python
train_ds = tf.keras.utils.image_dataset_from_directory(
    "fruits/train",
    image_size=(32, 32),
    batch_size=20
)
```
- Structure : `fruits/train/`, `fruits/validation/`, `fruits/test/`
- Taille : **32×32** pixels, RGB

### Architecture du modèle
```python
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),           # Normalisation
    tf.keras.layers.Conv2D(32, 3, activation="relu"),  # Convolution
    tf.keras.layers.MaxPooling2D(),              # Réduction
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),                   # Aplatissement
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(3)                     # 3 classes
])
```

### Couches CNN expliquées
| Couche | Description |
|--------|-------------|
| `Rescaling(1./255)` | Normalise pixels [0,255] → [0,1] |
| `Conv2D(32, 3)` | 32 filtres 3×3, détecte des motifs |
| `MaxPooling2D()` | Réduit la taille par 2 |
| `Flatten()` | Transforme en vecteur 1D |
| `Dense(3)` | Sortie pour 3 classes |

### Export TFLite
```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("model.tflite", 'wb') as f:
    f.write(tflite_model)
```

---

## 3. RNN/LSTM - Recurrent Neural Network

### Objectif
Prédire le cours de l'action **TATA** (séries temporelles).

### Dataset
```python
dataset_train = pd.read_csv('dataset/train_dataset.csv')
training_set = dataset_train.iloc[:, 1:2].values  # Colonne 'Open'
```

### Prétraitement
```python
from sklearn.preprocessing import MinMaxScaler

# 1. Normalisation MinMax [0, 1]
sc = MinMaxScaler(feature_range=(0,1))
training_set_scaled = sc.fit_transform(training_set)

# 2. Création séquences (fenêtre de 60 jours)
X_train = []
y_train = []
for i in range(60, 2035):
    X_train.append(training_set_scaled[i-60:i, 0])  # 60 jours précédents
    y_train.append(training_set_scaled[i, 0])       # Jour suivant

# 3. Reshape pour LSTM (samples, timesteps, features)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
```

### Architecture LSTM
```python
model = Sequential()

# 4 couches LSTM empilées
model.add(LSTM(units=50, return_sequences=True, input_shape=(60, 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(units=50))
model.add(Dropout(0.2))

# Sortie
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')
```

### Concepts LSTM
| Paramètre | Description |
|-----------|-------------|
| `units=50` | 50 neurones LSTM |
| `return_sequences=True` | Renvoie toute la séquence (empilage) |
| `Dropout(0.2)` | 20% des connexions désactivées (régularisation) |
| `input_shape=(60, 1)` | 60 pas de temps, 1 feature |

### Inverse Transform
```python
# Prédiction en valeurs normalisées
predicted_stock_price = model.predict(X_test)

# Retour aux valeurs réelles
predicted_stock_price = sc.inverse_transform(predicted_stock_price)
```

---

## Fichiers du Lab1

| Fichier | Description |
|---------|-------------|
| `Lab_ANN.py` | Classification Fashion MNIST |
| `Lab_ANN.ipynb` | Version notebook |
| `Lab_cnn_Bousmah.py` | Classification fruits CNN |
| `Lab_cnn_Bousmah.ipynb` | Version notebook |
| `Lab_RNN.py` | Prédiction stock LSTM |
| `Lab_lstm.py` | Même que RNN |
| `convert_fruit_to_tflite.py` | Conversion TFLite |
| `model.tflite` | Modèle fruits exporté |
| `tata_model.h5` | Modèle LSTM sauvegardé |
| `fruits/` | Dataset fruits |
| `dataset/` | Dataset stock TATA |

---

## Points clés pour l'examen

### ANN
1. **Flatten** : transforme image 2D → vecteur 1D
2. **Normalisation** : `/255.0` pour valeurs [0,1]
3. **Dense** : couche fully-connected

### CNN
4. **Conv2D** : extraction de features (filtres)
5. **MaxPooling2D** : réduction dimensionnelle
6. **TFLite** : format optimisé pour mobile

### RNN/LSTM
7. **Fenêtre glissante** : utilise N jours pour prédire jour N+1
8. **MinMaxScaler** : normalisation [0,1]
9. **return_sequences=True** : pour empiler des LSTM
10. **Dropout** : régularisation contre l'overfitting
11. **inverse_transform** : reconvertit prédictions normalisées

### Général
12. **SparseCategoricalCrossentropy** : loss pour classification multi-classes
13. **Adam** : optimiseur adaptatif populaire
14. **from_logits=True** : quand la dernière couche n'a pas de Softmax
