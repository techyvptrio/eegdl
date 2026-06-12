import torch
import torch.nn as nn
import cv2
import mediapipe as mp
import numpy as np

class MultiModalFusionNetwork(nn.Module):
    def __init__(self):
        super(MultiModalFusionNetwork, self).__init__()
        
        # 1. New EEG processing block (Transformer / Attention Based)
        self.eeg_transformer = nn.TransformerEncoderLayer(d_model=64, nhead=8)
        
        # 2. Camera Data Intake:
        # Mediapipe gives landmarks (x,y,z). Face Mesh = 468 landmarks.
        # Hands = 21 landmarks. Total input feature vector size is large.
        self.camera_processing = nn.Sequential(
            nn.Linear(468 * 3 + 21 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 3. Fusion Layer: Combining EEG and Camera features
        self.fusion_layer = nn.Sequential(
            nn.Linear(64 + 128, 64),
            nn.ReLU()
        )
        
        # 4. Final Classification Head
        self.classifier = nn.Linear(64, 2) # [Idle, Action Trigger]

    def forward(self, eeg_tensor, camera_vector):
        # Format EEG data
        eeg_features = self.eeg_transformer(eeg_tensor)
        
        # Process Camera landmark vector
        cam_features = self.camera_processing(camera_vector)
        
        # Concatenate and fuse
        fused = torch.cat((eeg_features, cam_features), dim=1)
        
        return self.classifier(fused)

# ---- Computer Vision Component (MediaPipe) ----
# This part of the engine runs parallel to the model to generate the data it needs.
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

def extract_live_camera_features(image_frame):
    """
    Takes a raw webcam frame, runs face mesh and hand tracking, and returns a combined feature vector.
    """
    with mp_face_mesh.FaceMesh(max_num_faces=1) as face_mesh, \
         mp_hands.Hands(max_num_hands=1) as hands:
        
        # Convert the image color (MediaPipe requires RGB)
        image_rgb = cv2.cvtColor(image_frame, cv2.COLOR_BGR2RGB)
        
        results_face = face_mesh.process(image_rgb)
        results_hands = hands.process(image_rgb)
        
        # Extract landmarks into flattened vectors
        face_landmarks = []
        if results_face.multi_face_landmarks:
            for landmark in results_face.multi_face_landmarks[0].landmark:
                face_landmarks.extend([landmark.x, landmark.y, landmark.z])
        else:
            face_landmarks = [0] * (468 * 3) # Fallback if no face is detected
            
        hand_landmarks = []
        if results_hands.multi_hand_landmarks:
            for landmark in results_hands.multi_hand_landmarks[0].landmark:
                hand_landmarks.extend([landmark.x, landmark.y, landmark.z])
        else:
            hand_landmarks = [0] * (21 * 3) # Fallback if no hand is detected
            
        # Combine the facial and hand landmark data into a unified feature vector
        camera_vector = np.concatenate((face_landmarks, hand_landmarks))
        return torch.tensor(camera_vector, dtype=torch.float32).unsqueeze(0)