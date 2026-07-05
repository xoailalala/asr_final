import os
from io import BytesIO

import librosa
import soundfile as sf
from datasets import load_dataset, load_from_disk, Audio
from transformers import Wav2Vec2Processor


def decode_audio(audio, target_sampling_rate=16000):
    source = BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"]
    samples, sampling_rate = sf.read(source, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sampling_rate != target_sampling_rate:
        samples = librosa.resample(
            samples, orig_sr=sampling_rate, target_sr=target_sampling_rate
        )
    return samples, target_sampling_rate

class VietnameseASRDataset:
    def __init__(self, model_name="../models/pretrained/local_pretrained_wav2vec2", dataset_name="vivos", local_dataset_path="../data/local_vivos_dataset"):
        self.dataset_name = dataset_name
        self.local_dataset_path = local_dataset_path
        # Processor contains both Feature Extractor (for audio) and Tokenizer (for text)
        # If 'local_pretrained_wav2vec2' does not exist, use "facebook/wav2vec2-base"
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        
    def load_and_prepare(self):
        if os.path.exists(self.local_dataset_path):
            print(f"Loading dataset {self.dataset_name} from local disk '{self.local_dataset_path}'...")
            dataset = load_from_disk(self.local_dataset_path)
        else:
            print(f"Loading dataset {self.dataset_name} from Hugging Face...")
            # VIVOS dataset has 'train' and 'test' splits
            dataset = load_dataset(self.dataset_name, trust_remote_code=True)
        
        # Decode ourselves to avoid the torchcodec dependency in newer datasets.
        dataset = dataset.cast_column("audio", Audio(decode=False))
        
        # Remove unwanted characters from Vietnamese text to clean labels
        import re
        # Đã sửa lại Regex: dùng r'' và đặt dấu '-' ở cuối để không bị lỗi nhận diện khoảng (range)
        chars_to_ignore_regex = r'[,\?.!;:\"“%‘”\-]'

        def remove_special_characters(batch):
            batch["sentence"] = re.sub(chars_to_ignore_regex, '', batch["sentence"]).lower()
            return batch

        print("Cleaning text data...")
        dataset = dataset.map(remove_special_characters)

        def prepare_dataset(batch):
            samples, sampling_rate = decode_audio(batch["audio"])
            
            # Batched output is "un-batched" to ensure mapping is correct
            batch["input_values"] = self.processor(
                samples, sampling_rate=sampling_rate
            ).input_values[0]
            batch["input_length"] = len(batch["input_values"])
            
            batch["labels"] = self.processor.tokenizer(batch["sentence"]).input_ids
            return batch
            
        print("Extracting features and tokenizing...")
        encoded_dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names["train"], num_proc=4)
        
        return encoded_dataset, self.processor

if __name__ == "__main__":
    # Test the dataset pipeline
    pipeline = VietnameseASRDataset()
    encoded_data, processor = pipeline.load_and_prepare()
    print("Dataset prepared successfully!")
    print(f"Train size: {len(encoded_data['train'])}")
    print(f"Test size: {len(encoded_data['test'])}")
