from __future__ import annotations  # Permite anotações de tipo futuras
import json  # Importa módulo para manipulação de JSON
from pathlib import Path  # Importa Path para manipulação de caminhos
import numpy as np  # Importa numpy para operações numéricas
import pandas as pd  # Importa pandas para manipulação de dados tabulares
from sklearn.model_selection import train_test_split  # Importa função para dividir dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder  # Importa scaler e encoder
from sklearn.metrics import classification_report, confusion_matrix  # Importa métricas de avaliação
import joblib  # Importa joblib para salvar artefatos
import tensorflow as tf  # Importa TensorFlow para redes neurais
from tensorflow.keras import layers, models, callbacks  # Importa componentes do Keras

PROJECT_DIR = Path(__file__).resolve().parent  # Define diretório do projeto
DATA_PATH = PROJECT_DIR / 'data' / 'processed' / 'gestures.csv'  # Caminho do dataset
MODELS_DIR = PROJECT_DIR / 'models'  # Caminho dos modelos
MODELS_DIR.mkdir(parents=True, exist_ok=True)  # Cria diretório dos modelos se não existir

if not DATA_PATH.exists():  # Verifica se o dataset existe
    raise SystemExit(f"Dataset não encontrado em {DATA_PATH}. Rode capture_dataset.py primeiro.")  # Encerra se não existir

# Carrega dados
print(f"Lendo dataset: {DATA_PATH}")  # Exibe mensagem de leitura
df = pd.read_csv(DATA_PATH)  # Lê o CSV do dataset
feature_cols = [c for c in df.columns if c.startswith('f')]  # Seleciona colunas de features
X = df[feature_cols].values.astype('float32')  # Extrai features e converte para float32
y = df['label'].values  # Extrai rótulos

# Encode labels
le = LabelEncoder()  # Cria label encoder
y_enc = le.fit_transform(y)  # Codifica rótulos

# Split
X_train, X_test, y_train, y_test = train_test_split(  # Divide em treino e teste
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc  # 20% teste, estratificado
)

# Scale
scaler = StandardScaler()  # Cria scaler
X_train = scaler.fit_transform(X_train)  # Ajusta e transforma treino
X_test = scaler.transform(X_test)  # Transforma teste

n_classes = len(le.classes_)  # Número de classes
input_dim = X_train.shape[1]  # Número de features
print(f"n_features={input_dim}, n_classes={n_classes}, classes={list(le.classes_)}")  # Exibe info

# Modelo MLP simples
model = models.Sequential([  # Cria modelo sequencial
    layers.Input(shape=(input_dim,)),  # Camada de entrada
    layers.Dense(256, activation='relu'),  # Camada densa 256 neurônios
    layers.Dropout(0.3),  # Dropout 30%
    layers.Dense(128, activation='relu'),  # Camada densa 128 neurônios
    layers.Dropout(0.2),  # Dropout 20%
    layers.Dense(n_classes, activation='softmax')  # Camada de saída softmax
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])  # Compila modelo

cb = [  # Lista de callbacks
    callbacks.EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True),  # Early stopping
    callbacks.ModelCheckpoint(filepath=str(MODELS_DIR / 'gesture_model.keras'),  # Salva melhor modelo
                              monitor='val_accuracy', save_best_only=True)
]

hist = model.fit(  # Treina modelo
    X_train, y_train,  # Dados de treino
    validation_split=0.2,  # 20% para validação
    epochs=120,  # Número de épocas
    batch_size=64,  # Tamanho do batch
    callbacks=cb,  # Callbacks
    verbose=2  # Verbosidade
)

# Avaliação
print("
Avaliando no conjunto de teste...")  # Mensagem de avaliação
loss, acc = model.evaluate(X_test, y_test, verbose=0)  # Avalia no teste
print(f"Teste: loss={loss:.4f} acc={acc:.4f}")  # Exibe resultados

# Relatório
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)  # Prediz classes no teste
print("
Classification report:
", classification_report(y_test, y_pred, target_names=list(le.classes_)))  # Exibe relatório
print("
Matriz de confusão:
", confusion_matrix(y_test, y_pred))  # Exibe matriz de confusão

# Salva artefatos
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')  # Salva scaler
joblib.dump(le, MODELS_DIR / 'label_encoder.pkl')  # Salva label encoder

# Config das features
config = {  # Dicionário de configuração
    'feature_version': 1,  # Versão das features
    'include_angles': True,  # Se inclui ângulos
    'n_features': int(input_dim)  # Número de features
}
with open(MODELS_DIR / 'config.json', 'w', encoding='utf-8') as f:  # Abre arquivo de config
    json.dump(config, f, ensure_ascii=False, indent=2)  # Salva config em JSON

print("
✅ Artefatos salvos em:")  # Mensagem de sucesso
print(f" - {MODELS_DIR / 'gesture_model.keras'}")  # Caminho do modelo
print(f" - {MODELS_DIR / 'scaler.pkl'}")  # Caminho do scaler
print(f" - {MODELS_DIR / 'label_encoder.pkl'}")  # Caminho do label encoder
print(f" - {MODELS_DIR / 'config.json'}")  #