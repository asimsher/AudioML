import io

from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
from torchaudio import transforms
import os
import torch.nn.functional as F
import soundfile as sf
import streamlit as st

class CheckAudio(nn.Module):
    def __init__(self, num_classes=35):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
labels = torch.load('label.pth')
index_to_labels = {ind: lab for ind, lab in enumerate(labels)}
model = CheckAudio()
model.load_state_dict(torch.load('model_speech_commands.pth', map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64
)

max_len = 100


def change_audio(waveform, sample_rate):
    if sample_rate != 16000:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = new_sr(torch.tensor(waveform))
    spec = transform(waveform).squeeze(0)
    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))
    return spec


check_audio = FastAPI()
st.title('Model SPEACH_COMANDS')
st.text('Загрузите аудиофайл для распознавания команды')
audiofile = st.file_uploader('Выберите файл', type='wav')
if not audiofile:
    st.warning("Загрузите  .wav файл" )
else:
    st.audio(audiofile)

audiofile2 = st.audio_input('Запишите аудио')
if not audiofile2:
    st.warning('Загрузите голосовой аудио')
else:
    st.audio(audiofile2)

if st.button('Распознать'):
    try:
        if not audiofile2:
            audio = audiofile.read()
        elif not audiofile:
            audio = audiofile2.read()
        else:
            audio = st.warning('Кезек менен!')
        wf, sr = sf.read(io.BytesIO(audio), dtype='float32')
        wf = torch.tensor(wf).T

        spec = change_audio(wf, sr).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(spec)
            pred = torch.argmax(y_pred, dim=1).item()
            st.write({'Индекс': pred,'Class': index_to_labels[pred]})

    except Exception as e:
        st.error( f'Ката кетти кайрадан кылып көр!'
                  f' Кезек менен иштет экөө чогу иштебейт!')

