import argparse
import os

import librosa
import numpy as np
import soundfile as sf
import torch
from PIL import Image
from scipy.signal import stft
from torchvision import transforms

from pctn_rcnn_transformer import CNNTransformerRegressor
from utils import Afilter, amplitude


def validate_audio(sound: np.ndarray, sr: int, expected_srs=(48000, 44100), expected_duration: float = 5.0) -> None:
    if sr not in expected_srs:
        raise ValueError(
            f"音频采样率不符合要求: 当前 {sr} Hz, 需要 48000 Hz 或 44100 Hz"
        )

    duration = len(sound) / sr
    # 允许 1 ms 误差，避免浮点误差导致误判
    if abs(duration - expected_duration) > 1e-3:
        raise ValueError(f"音频时长不符合要求: 当前 {duration:.3f} s, 需要 {expected_duration:.3f} s")


def wav_to_spectrogram(sound: np.ndarray, sr: int, target_amplitude: float = 60.0, nperseg: int = 512) -> np.ndarray:
    sound = amplitude(sound, sr, target_amplitude)
    filtered_sound = Afilter(sound, sr)
    _, _, stft_data = stft(filtered_sound, sr, nperseg=nperseg)
    spec_db = librosa.amplitude_to_db(np.abs(stft_data), ref=np.max)
    spec_db = np.flipud(spec_db)
    return spec_db


def spectrogram_to_tensor(spec_db: np.ndarray) -> torch.Tensor:
    spec_min = np.min(spec_db)
    spec_max = np.max(spec_db)
    if spec_max - spec_min < 1e-8:
        spec_norm = np.zeros_like(spec_db, dtype=np.float32)
    else:
        spec_norm = ((spec_db - spec_min) / (spec_max - spec_min) * 255.0).astype(np.uint8)

    # 灰度频谱复制为 3 通道，匹配 224x224x3 输入
    rgb_image = np.stack([spec_norm, spec_norm, spec_norm], axis=-1)
    image = Image.fromarray(rgb_image, mode="RGB")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = transform(image).unsqueeze(0)
    return tensor


def load_model(model_path: str, device: torch.device) -> CNNTransformerRegressor:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    model = CNNTransformerRegressor().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def infer_pctn(wav_path: str, model_path: str, device: str) -> float:
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"音频文件不存在: {wav_path}")

    sound, sr = sf.read(wav_path)
    if sound.ndim > 1:
        sound = sound[:, 0]

    validate_audio(sound, sr, expected_srs=(48000, 44100), expected_duration=5.0)
    spec_db = wav_to_spectrogram(sound, sr)
    input_tensor = spectrogram_to_tensor(spec_db).to(torch.device(device))

    model = load_model(model_path, torch.device(device))
    with torch.no_grad():
        pred = model(input_tensor)
    return float(pred.item())


def main():
    parser = argparse.ArgumentParser(description="PcTN 回归推理 Demo（输入 48kHz/44.1kHz、5s 音频）")
    parser.add_argument(
        "--wav_path",
        type=str,
        required=True,
        help="输入音频路径，要求采样率 48kHz 或 44.1kHz，且时长 5s",
    )
    parser.add_argument("--model_path", type=str, default="pctn_rcnn_transformer.pth", help="模型权重路径")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="推理设备")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise EnvironmentError("指定 device=cuda，但当前环境不可用 CUDA。请改为 --device cpu 或检查 GPU 环境。")

    pctn = infer_pctn(args.wav_path, args.model_path, args.device)
    print(f"PcTN: {pctn:.6f}")


if __name__ == "__main__":
    main()
