import time  # Importa módulo para manipulação de tempo
from collections import deque  # Importa deque para buffer circular
from pathlib import Path  # Importa Path para manipulação de caminhos
import json  # Importa json para ler arquivos de configuração
import cv2  # Importa OpenCV para captura e exibição de imagens
import numpy as np  # Importa numpy para operações numéricas
import mediapipe as mp  # Importa MediaPipe para detecção de mãos
import joblib  # Importa joblib para carregar modelos serializados
import tensorflow as tf  # Importa TensorFlow para inferência do modelo
from utils.features import extract_features  # Importa função de extração de features

PROJECT_DIR = Path(__file__).resolve().parent  # Define diretório do projeto
MODELS_DIR = PROJECT_DIR / 'models'  # Define diretório dos modelos

MODEL_PATH = MODELS_DIR / 'gesture_model.keras'  # Caminho do modelo treinado
SCALER_PATH = MODELS_DIR / 'scaler.pkl'  # Caminho do scaler
LE_PATH = MODELS_DIR / 'label_encoder.pkl'  # Caminho do label encoder
CONFIG_PATH = MODELS_DIR / 'config.json'  # Caminho do arquivo de configuração

if not MODEL_PATH.exists():  # Verifica se o modelo existe
    print("""
⚠️ Modelo não encontrado. Rode:
   python capture_dataset.py  (coletar dados)
   python train.py            (treinar modelo)
""")
    # Continua apenas com detecção (sem classificação)

# Carrega modelo e pré-processadores se existirem
model = None  # Inicializa variável do modelo
scaler = None  # Inicializa variável do scaler
le = None  # Inicializa variável do label encoder
include_angles = True  # Inicializa flag de ângulos
try:
    if MODEL_PATH.exists():  # Se o modelo existe
        model = tf.keras.models.load_model(MODEL_PATH)  # Carrega modelo
        scaler = joblib.load(SCALER_PATH)  # Carrega scaler
        le = joblib.load(LE_PATH)  # Carrega label encoder
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:  # Abre config
            cfg = json.load(f)  # Carrega config
            include_angles = bool(cfg.get('include_angles', True))  # Lê flag de ângulos
        print(f"Modelo carregado. Classes: {list(le.classes_)}")  # Mostra classes
except Exception as e:  # Se erro ao carregar
    print(f"Erro ao carregar modelo/artefatos: {e}")  # Mostra erro

mp_hands = mp.solutions.hands  # Inicializa módulo de mãos do MediaPipe
mp_draw = mp.solutions.drawing_utils  # Inicializa utilitário de desenho
hands = mp_hands.Hands(  # Cria objeto de detecção de mãos
    static_image_mode=False,  # Usa modo de vídeo
    max_num_hands=2,  # Detecta até 2 mãos
    model_complexity=1,  # Complexidade do modelo
    min_detection_confidence=0.5,  # Confiança mínima de detecção
    min_tracking_confidence=0.5,  # Confiança mínima de rastreamento
)

cap = cv2.VideoCapture(0)  # Inicializa captura da webcam
if not cap.isOpened():  # Verifica se abriu a câmera
    raise SystemExit("Não foi possível abrir a câmera (id=0).")  # Encerra se não abrir

# Suavização de predições por mão (Left/Right)
window = 5  # Tamanho da janela de suavização
buffers = {'Left': deque(maxlen=window), 'Right': deque(maxlen=window)}  # Buffers para cada mão

show_fps = True  # Flag para mostrar FPS
show_landmarks = True  # Flag para mostrar landmarks

try:
    prev = time.time()  # Tempo inicial para cálculo de FPS
    fps = 0.0  # Inicializa FPS
    while True:  # Loop principal
        ok, frame = cap.read()  # Captura frame da webcam
        if not ok:  # Se não capturou
            break  # Sai do loop

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Converte frame para RGB
        results = hands.process(img_rgb)  # Processa imagem para detectar mãos

        h, w = frame.shape[:2]  # Obtém altura e largura do frame

        if results.multi_hand_landmarks:  # Se detectou mãos
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):  # Para cada mão
                label = handedness.classification[0].label  # 'Left' ou 'Right'

                if show_landmarks:  # Se deve mostrar landmarks
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)  # Desenha landmarks

                # Classificação, se modelo carregado
                if model is not None:  # Se modelo existe
                    feats = extract_features(hand_landmarks, handedness_label=label, include_angles=include_angles)  # Extrai features
                    X = feats.reshape(1, -1)  # Formata para entrada do modelo
                    X = scaler.transform(X)  # Aplica scaler
                    preds = model.predict(X, verbose=0)  # Faz predição
                    cls_id = int(np.argmax(preds))  # Obtém id da classe
                    prob = float(np.max(preds))  # Obtém probabilidade
                    buffers[label].append((cls_id, prob))  # Adiciona ao buffer

                    # Suaviza por maioria + média de prob
                    if len(buffers[label]) > 0:  # Se buffer não vazio
                        ids = [p[0] for p in buffers[label]]  # Lista de ids
                        probs = [p[1] for p in buffers[label]]  # Lista de probabilidades
                        # classe mais comum
                        vals, cnts = np.unique(ids, return_counts=True)  # Conta ocorrências
                        cls_id = int(vals[int(np.argmax(cnts))])  # Classe mais comum
                        prob = float(np.mean([probs[i] for i, k in enumerate(ids) if k == cls_id]))  # Média da probabilidade

                    cls_name = le.inverse_transform([cls_id])[0]  # Nome da classe
                    text = f"{cls_name} ({prob*100:.0f}%)"  # Texto para exibir
                    cv2.putText(frame, text, (10, 30 if label=='Left' else 60),  # Escreve texto no frame
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                else:  # Se não tem modelo
                    cv2.putText(frame, f"{label} hand detectada", (10, 30 if label=='Left' else 60),  # Escreve texto de detecção
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,255), 2)

        # FPS
        if show_fps:  # Se deve mostrar FPS
            now = time.time()  # Tempo atual
            dt = now - prev  # Diferença de tempo
            prev = now  # Atualiza tempo anterior
            fps = 0.9*fps + 0.1*(1.0/dt) if dt > 0 else fps  # Calcula FPS suavizado
            cv2.putText(frame, f"FPS: {fps:5.1f}", (w-150, 30),  # Escreve FPS no frame
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow('Reconhecimento de Gestos (Real-time)', frame)  # Exibe frame na janela
        k = cv2.waitKey(1) & 0xFF  # Lê tecla pressionada
        if k == ord('q'):  # Se pressionou 'q'
            break  # Sai do loop
        elif k == ord('h'):  # Se pressionou 'h'
            show_landmarks = not show_landmarks  # Alterna exibição de landmarks
        elif k == ord('f'):  # Se pressionou 'f'
            show_fps = not show_fps  # Alterna exibição de FPS

finally:
    cap.release()  # Libera a câmera
    cv2.destroyAllWindows()  # Fecha todas