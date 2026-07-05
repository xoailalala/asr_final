import torch
from datasets import load_from_disk, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import random
from jiwer import wer, cer
import soundfile as sf
import librosa
from io import BytesIO

def main():
    print("Đang tải model và processor...")
    model_path = "../models/checkpoints/phowhisper-vivos-vi/lr_1e-05/best_model"
    
    # Tải processor và model
    processor = WhisperProcessor.from_pretrained(model_path, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(model_path, local_files_only=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    print("Đang tải dataset tập test...")
    dataset = load_from_disk("../data/local_vivos_dataset")
    test_ds = dataset["test"].cast_column("audio", Audio(decode=False))
    
    # Chọn ngẫu nhiên 5 mẫu để in ra
    num_samples = 5
    indices = random.sample(range(len(test_ds)), num_samples)
    
    print("\n" + "="*50)
    print("KẾT QUẢ DỰ ĐOÁN (Truth vs Prediction)")
    print("="*50)
    
    truths = []
    preds = []
    
    for i in indices:
        sample = test_ds[i]
        
        # Đọc audio thủ công (giống hệt trong file train_phowhisper.py)
        audio_data = sample["audio"]
        source = BytesIO(audio_data["bytes"]) if audio_data.get("bytes") else audio_data["path"]
        samples, sampling_rate = sf.read(source, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if sampling_rate != 16000:
            samples = librosa.resample(samples, orig_sr=sampling_rate, target_sr=16000)
        
        audio = samples
        truth = sample["sentence"]
        truths.append(truth)
        
        # Đưa vào model
        input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        
        # Tạo output
        with torch.no_grad():
            predicted_ids = model.generate(input_features, language="vi", task="transcribe")
        
        # Giải mã ra chữ
        prediction = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        preds.append(prediction)
        
        print(f"ID: {sample['id']}")
        print(f"Thực tế (Truth): {truth}")
        print(f"Dự đoán (Pred) : {prediction}")
        print("-" * 50)
        
    # Tính các metrics (Ép về chữ thường hết để bỏ qua lỗi do viết hoa chữ cái đầu)
    truths_lower = [t.lower() for t in truths]
    preds_lower = [p.lower() for p in preds]
    
    sample_wer = wer(truths_lower, preds_lower)
    sample_cer = cer(truths_lower, preds_lower)
    
    print(f"\nWord Error Rate (trên {num_samples} mẫu này): {sample_wer:.2%}")
    print(f"Character Error Rate (trên {num_samples} mẫu này): {sample_cer:.2%}")
    print("-> Trong ASR, Confusion Matrix không được sử dụng vì mô hình sinh ra một chuỗi độ dài tuỳ ý, thay vào đó người ta dùng CER (độ lỗi từng ký tự) và WER (độ lỗi từng từ) để đánh giá chi tiết!")

if __name__ == "__main__":
    main()
