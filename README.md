# Hand Gesture Recognition (Real-time)

<img src="https://raw.githubusercontent.com/google/mediapipe/main/docs/images/hand_landmarks.png" alt="MediaPipe Hand Landmarks" width="400"/>

> Sistema de reconhecimento de gestos de mão em tempo real usando **MediaPipe** para detecção, **TensorFlow/Keras** para classificação e **OpenCV** para captura de vídeo.

## Exemplos de Gestos Suportados

| Gesto        | Nome         | Emoji |
|--------------|--------------|-------|
| 👍           | thumbs_up    | 👍    |
| ✋           | palm_open    | ✋    |
| ✊           | fist         | ✊    |
| ✌️           | peace        | ✌️    |

<img src="https://user-images.githubusercontent.com/mediapipe-gestures-examples.png" alt="Exemplo de Gestos" width="600"/>

---

## Estrutura do Projeto

```
hand_gesture_recognition/
├─ data/
│  └─ processed/
│     └─ gestures.csv            # Dataset capturado (features + rótulos)
├─ models/                       # Modelos e artefatos salvos
├─ utils/
│  ├─ __init__.py
│  └─ features.py                # Extração e normalização de features
├─ capture_dataset.py            # Script para capturar e rotular amostras
├─ train.py                      # Treino do classificador (MLP)
├─ main.py                       # Inferência em tempo real (webcam)
├─ requirements.txt
└─ README.md
```

---

## Instalação e Ambiente (VS Code)

```bash
python -m venv .venv
# Windows
.venv\Scripts\Activate
# Linux/Mac
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 1. Captura do Dataset

Execute o script para capturar amostras dos gestos usando sua webcam:

```bash
python capture_dataset.py
```

**Teclas:**  
`1=👍` | `2=✋` | `3=✊` | `4=✌️` | `q=sair`

---

## 2. Treinamento do Modelo

Após capturar os dados, treine o classificador:

```bash
python train.py
```

---

## 3. Execução em Tempo Real

Faça a inferência dos gestos em tempo real pela webcam:

```bash
python main.py
```

---

## Dicas para Melhor Desempenho

- Use boa iluminação.
- Capture dados variados (ângulos, distâncias, mãos esquerda/direita).
- Balanceie o número de amostras por classe.
- Se a acurácia estiver baixa, colete mais dados e re-treine.

---

## Exemplos Visuais

<img src="https://raw.githubusercontent.com/google/mediapipe/main/docs/images/hand_landmarks.png" alt="Landmarks MediaPipe" width="350"/>
<img src="https://opencv-python-tutroals.readthedocs.io/en/latest/_images/hand_gesture_example.jpg" alt="Exemplo de Webcam" width="350"/>

---

## Referências

- [MediaPipe Hands](https://google.github.io/mediapipe/solutions/hands.html)
- [TensorFlow/Keras](https://www.tensorflow.org/)
- [OpenCV](https://opencv.org/)

---