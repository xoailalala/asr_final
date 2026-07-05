import os
import urllib.request
import tarfile
from datasets import Dataset, DatasetDict, Audio

def download_and_extract(url, extract_to):
    tar_path = "../data/vivos.tar.gz"
    if not os.path.exists(tar_path):
        print(f"Đang tải dữ liệu gốc từ {url} (File khá lớn, có thể mất vài phút)...")
        urllib.request.urlretrieve(url, tar_path)
    else:
        print("Đã tìm thấy file vivos.tar.gz, bỏ qua bước tải.")
    
    if not os.path.exists(os.path.join(extract_to, "vivos")):
        print(f"Đang giải nén file {tar_path}...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=extract_to)
        print("Giải nén hoàn tất.")
    else:
        print("Đã giải nén dữ liệu từ trước.")

def build_dataset(data_dir):
    splits = ["train", "test"]
    dataset_dict = {}
    
    for split in splits:
        print(f"Đang xử lý tập {split}...")
        prompts_path = os.path.join(data_dir, "vivos", split, "prompts.txt")
        waves_dir = os.path.join(data_dir, "vivos", split, "waves")
        
        data = []
        # Đọc file chứa chữ (transcript)
        with open(prompts_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    file_id = parts[0]
                    text = parts[1]
                    speaker_id = file_id.split("_")[0]
                    
                    audio_path = os.path.join(waves_dir, speaker_id, file_id + ".wav")
                    
                    if os.path.exists(audio_path):
                        data.append({
                            "id": file_id,
                            "sentence": text,
                            "audio": audio_path
                        })
        
        # Tạo Hugging Face Dataset từ list dict
        ds = Dataset.from_list(data)
        # Chuyển đổi cột audio thành dạng sóng tần số 16000Hz (Bắt buộc cho Wav2Vec2)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        dataset_dict[split] = ds
        
    return DatasetDict(dataset_dict)

def main():
    # Sử dụng link backup từ Zenodo (server của CERN) vì server trường KHTN đang bị sập/timeout
    vivos_url = "https://zenodo.org/record/7068130/files/vivos.tar.gz"
    extract_dir = "../data/raw_vivos"
    local_dir = "../data/local_vivos_dataset"
    
    # 1. Tải và giải nén thủ công
    download_and_extract(vivos_url, extract_dir)
    
    # 2. Xây dựng dataset format chuẩn của HuggingFace
    print("\nĐang tạo Hugging Face Dataset từ dữ liệu gốc...")
    hf_dataset = build_dataset(extract_dir)
    
    # 3. Lưu vào máy
    print(f"\nĐang nén và lưu dataset vào thư mục '{local_dir}'...")
    hf_dataset.save_to_disk(local_dir)
    print(f"\nHoàn tất! Dataset đã được chuẩn bị xong tại: {os.path.abspath(local_dir)}")
    print("Bạn có thể chạy python train.py offline hoàn toàn.")

if __name__ == "__main__":
    main()