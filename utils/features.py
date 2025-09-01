
from __future__ import annotations
import numpy as np
from typing import List

# Índices dos landmarks (MediaPipe Hands):
# 0: WRIST, 1-4: THUMB, 5-8: INDEX, 9-12: MIDDLE, 13-16: RING, 17-20: PINKY
FINGERS = {
    'thumb':  [1, 2, 3, 4],
    'index':  [5, 6, 7, 8],
    'middle': [9,10,11,12],
    'ring':   [13,14,15,16],
    'pinky':  [17,18,19,20],
}

# Pares para ângulos (MCP->PIP e PIP->DIP) por dedo
PAIR_ANGLES = [
    (1,2,3),   # polegar
    (2,3,4),   # polegar
    (5,6,7),   # indicador
    (6,7,8),
    (9,10,11), # médio
    (10,11,12),
    (13,14,15),# anelar
    (14,15,16),
    (17,18,19),# mínimo
    (18,19,20),
]

def _angle_between(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-6) -> float:
    """Ângulo (rad) entre dois vetores 3D. Retorna 0 se algum vetor tem norma ~0."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < eps or n2 < eps:
        return 0.0
    cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cosang))

def landmarks_to_array(hand_landmarks) -> np.ndarray:
    """Converte landmarks do MediaPipe para array (21,3) em coordenadas relativas [0..1]."""
    pts = []
    for lm in hand_landmarks.landmark:
        pts.append([lm.x, lm.y, lm.z])
    return np.asarray(pts, dtype=np.float32)

def normalize_landmarks(pts: np.ndarray, is_left: bool) -> np.ndarray:
    """
    Normaliza landmarks:
    - Translada para o punho (índice 0) no (0,0,0)
    - Escala pelo maior raio (max(||p||)) para invariante a escala
    - Espelha mãos esquerdas no eixo X para um espaço canônico
    Retorna shape (21,3).
    """
    pts = pts.copy()
    # translada pelo punho
    wrist = pts[0].copy()
    pts -= wrist
    # escala por máximo raio no plano XY
    radii = np.linalg.norm(pts[:, :2], axis=1)
    scale = np.max(radii)
    if scale > 0:
        pts[:, :2] /= scale
        pts[:, 2] /= scale
    # espelha mão esquerda para canônico
    if is_left:
        pts[:, 0] *= -1.0
    return pts

def compute_joint_angles(pts: np.ndarray) -> np.ndarray:
    """Computa 10 ângulos de curvatura (rad) dos dedos a partir de pontos normalizados."""
    angs: List[float] = []
    for a, b, c in PAIR_ANGLES:
        v1 = pts[b] - pts[a]
        v2 = pts[c] - pts[b]
        angs.append(_angle_between(v1, v2))
    return np.asarray(angs, dtype=np.float32)

def extract_features(hand_landmarks, handedness_label: str, include_angles: bool = True) -> np.ndarray:
    """
    Extrai vetor de features a partir de landmarks do MediaPipe.
    - Normaliza (translada punho, escala, espelha mão esquerda)
    - Flatten de (21,3) => 63
    - (Opcional) concatena 10 ângulos => total 73
    """
    raw = landmarks_to_array(hand_landmarks)
    is_left = (handedness_label.lower().startswith('left'))
    norm = normalize_landmarks(raw, is_left=is_left)
    feats = norm.reshape(-1)
    if include_angles:
        angs = compute_joint_angles(norm)
        feats = np.concatenate([feats, angs], axis=0)
    return feats.astype(np.float32)

def feature_size(include_angles: bool = True) -> int:
    return 63 + (10 if include_angles else 0)
