import os
import torch
import librosa
import argparse
import numpy as np
import soundfile as sf
from time import time
from tqdm import tqdm
import onnxruntime as ort
from models import Conv_TDF_net_trim

parser = argparse.ArgumentParser()
parser.add_argument('--mode', type=str, default='Vocals + Instrumental')
parser.add_argument('--device', type=str, default='cpu')
args, unknown = parser.parse_known_args()

device = torch.device(args.device)

class Predictor:
    def prediction_setup(self):
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if args.device == 'cuda' else ['CPUExecutionProvider']
        self.model = Conv_TDF_net_trim(device, False, 'Conv-TDF', 'vocals', 0.0001, 0, 11, 3, 32, 3072, 8, bn=8, bias=False)
        cwd = os.getcwd()
        voc_ft_path = os.path.join(cwd, 'model', 'UVR-MDX-NET-Voc_FT.onnx')
        if os.path.exists(voc_ft_path):
            print(f"LOADED: {voc_ft_path}")
            self.voc_ft_session = ort.InferenceSession(voc_ft_path, providers=providers)
        else:
            print(f"ERROR: Model not found at {voc_ft_path}")
            raise FileNotFoundError(f"Model not found: {voc_ft_path}")

    def prediction(self, mixture_file_path, bass_file_path, drums_file_path, other_file_path, vocals_file_path):
        mix, rate = librosa.load(mixture_file_path, sr=44100, mono=False)
        if mix.ndim == 1:
            mix = np.ascontiguousarray(np.stack([mix, mix], 0))
        sources = self.demix(mix) 
        file_paths = [bass_file_path, drums_file_path, other_file_path, vocals_file_path]
        for i in range(len(file_paths)):
            if file_paths[i] is not None:
                sf.write(file_paths[i], sources[i].T, 44100)

    def demix(self, mix):
        print("MODE: MDX-V2 VOC-FT (2-STEM)")
        vocals = self.demix_base(mix) 
        if vocals.shape[1] > mix.shape[1]:
            vocals = vocals[:, :mix.shape[1]]
        elif vocals.shape[1] < mix.shape[1]:
            vocals = np.pad(vocals, ((0,0), (0, mix.shape[1]-vocals.shape[1])))
        instrumental = mix - vocals
        silence = np.zeros_like(vocals)
        return [silence, silence, instrumental, vocals]

    def demix_base(self, mix):
        n_sample = mix.shape[1]
        model = self.model
        trim = model.n_fft // 2
        gen_size = model.chunk_size - 2 * trim
        pad = gen_size - (n_sample % gen_size)
        mix_p = np.concatenate((np.zeros((2, trim)), mix, np.zeros((2, pad)), np.zeros((2, trim))), 1)
        mix_waves = []
        for i in range(0, n_sample + pad, gen_size):
            chunk = mix_p[:, i:i + model.chunk_size]
            mix_waves.append(chunk)
        tar_waves_list = []
        input_name = self.voc_ft_session.get_inputs()[0].name
        print(f"Processing {len(mix_waves)} audio chunks...")
        for chunk in tqdm(mix_waves, desc="Demixing", unit="chunk"):
            chunk_tensor = torch.tensor(np.array([chunk]), dtype=torch.float32).to(device)
            with torch.no_grad():
                spec = model.stft(chunk_tensor).cpu().numpy()
                tar_onnx = self.voc_ft_session.run(None, {input_name: spec})[0]
                tar_chunk = model.istft(torch.tensor(tar_onnx).to(device))
                tar_waves_list.append(tar_chunk[:, :, trim:-trim])
        tar_waves = torch.cat(tar_waves_list, dim=2)
        tar_signal = tar_waves.permute(1, 0, 2).reshape(2, -1).cpu().numpy()
        return tar_signal[:, :n_sample]

if __name__ == "__main__":
    submission = Predictor()
    submission.prediction_setup()
    input_wav = os.path.join("data", "test", "job", "mixture.wav")
    output_dir = os.path.join("results", "job")
    os.makedirs(output_dir, exist_ok=True)
    submission.prediction(
        input_wav, 
        None, None,
        os.path.join(output_dir, "other.wav"), 
        os.path.join(output_dir, "vocals.wav")
    )
    print("Successfully completed music demixing...")