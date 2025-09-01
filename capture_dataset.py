import cv2  # Importa a biblioteca OpenCV para captura e manipulação de imagens
import mediapipe as mp  # Importa MediaPipe para detecção de mãos
import pandas as pd  # Importa pandas para manipulação de dados tabulares
from pathlib import Path  # Importa Path para manipulação de caminhos de arquivos
from datetime import datetime  # Importa datetime para registrar timestamps
from utils.features import extract_features  # Importa função para extrair features das mãos

PROJECT_DIR = Path(__file__).resolve().parent  # Define o diretório do projeto como o diretório do arquivo atual
DATA_PATH = PROJECT_DIR / 'data' / 'processed' / 'gestures.csv'  # Define o caminho do arquivo CSV de saída
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)  # Cria o diretório de saída se não existir

CLASS_MAP = {  # Mapeia teclas para nomes de gestos
    '1': 'thumbs_up',   # 👍
    '2': 'palm_open',   # ✋
    '3': 'fist',        # ✊
    '4': 'peace',       # ✌️
}

print("
[Captura] Teclas: 1=👍  2=✋  3=✊  4=✌️   |   q=SAIR
")  # Exibe instruções iniciais no terminal

mp_hands = mp.solutions.hands  # Inicializa o módulo de mãos do MediaPipe
mp_draw = mp.solutions.drawing_utils  # Inicializa utilitário de desenho do MediaPipe

hands = mp_hands.Hands(  # Cria objeto para detecção de mãos
    static_image_mode=False,  # Usa modo de vídeo (não estático)
    max_num_hands=2,  # Detecta até 2 mãos
    model_complexity=1,  # Define complexidade do modelo
    min_detection_confidence=0.5,  # Confiança mínima para detecção
    min_tracking_confidence=0.5,  # Confiança mínima para rastreamento
)

cap = cv2.VideoCapture(0)  # Inicializa captura de vídeo da webcam (id=0)
if not cap.isOpened():  # Verifica se a câmera foi aberta corretamente
    raise SystemExit("Não foi possível abrir a câmera (id=0).")  # Encerra se não abrir

# Carrega contagem inicial
if DATA_PATH.exists():  # Se o arquivo CSV já existe
    df = pd.read_csv(DATA_PATH)  # Carrega o CSV existente
    counts = df['label'].value_counts().to_dict()  # Conta amostras por classe
else:
    counts = {}  # Inicializa contagem vazia

try:
    while True:  # Loop principal de captura
        ok, frame = cap.read()  # Captura um frame da webcam
        if not ok:  # Se não capturou corretamente
            break  # Sai do loop
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Converte imagem para RGB
        results = hands.process(img_rgb)  # Processa imagem para detectar mãos

        h, w = frame.shape[:2]  # Obtém altura e largura do frame
        info_lines = [f"Amostras: " + ', '.join([f"{k}:{counts.get(k,0)}" for k in CLASS_MAP.values()])]  # Monta linha de informações de contagem

        if results.multi_hand_landmarks:  # Se foram detectadas mãos
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):  # Para cada mão detectada
                label = handedness.classification[0].label  # Obtém rótulo da mão ('Left' ou 'Right')
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)  # Desenha landmarks da mão
                # Desenha rótulo da mão
                cv2.putText(frame, label, (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)  # Escreve o rótulo da mão no frame

        # Mostra instruções
        y0 = 25  # Posição inicial do texto
        for i, text in enumerate(info_lines + ["Teclas: 1=👍 2=✋ 3=✊ 4=✌️ | q = sair"]):  # Para cada linha de instrução
            cv2.putText(frame, text, (10, y0 + 22*i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50,220,50), 2)  # Escreve instrução no frame

        cv2.imshow('Captura de Dataset (Gestos)', frame)  # Exibe o frame na janela
        key = cv2.waitKey(1) & 0xFF  # Lê tecla pressionada

        if key == ord('q'):  # Se pressionou 'q'
            break  # Sai do loop

        keychr = chr(key) if 32 <= key <= 126 else ''  # Converte código da tecla para caractere
        if keychr in CLASS_MAP and results.multi_hand_landmarks:  # Se tecla corresponde a um gesto e há mão detectada
            # Salva a PRIMEIRA mão detectada na cena para evitar duplicidades por frame
            hand_landmarks = results.multi_hand_landmarks[0]  # Seleciona landmarks da primeira mão
            handedness = results.multi_handedness[0].classification[0].label  # Seleciona rótulo da primeira mão
            feats = extract_features(hand_landmarks, handedness_label=handedness, include_angles=True)  # Extrai features da mão

            row = {  # Monta linha de dados para salvar
                **{f'f{i}': float(v) for i, v in enumerate(feats.tolist())},  # Features extraídas
                'label': CLASS_MAP[keychr],  # Rótulo do gesto
                'hand': handedness,  # Lado da mão
                'timestamp': datetime.utcnow().isoformat(),  # Timestamp UTC
            }
            # Append em CSV
            df_row = pd.DataFrame([row])  # Cria DataFrame com a linha
            header = not DATA_PATH.exists()  # Define se deve escrever cabeçalho
            df_row.to_csv(DATA_PATH, mode='a', index=False, header=header)  # Salva linha no CSV
            counts[row['label']] = counts.get(row['label'], 0) + 1  # Atualiza contagem de amostras

finally:
    cap.release()  # Libera a câmera
    cv2.destroyAllWindows()  # Fecha todas as