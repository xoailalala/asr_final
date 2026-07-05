import os
from transformers import Wav2Vec2Model, Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2CTCTokenizer

def download_model():
    model_id = "facebook/wav2vec2-base"
    local_dir = "../models/pretrained/local_pretrained_wav2vec2"
    
    print(f"Bắt đầu tải model {model_id} về thư mục {local_dir}...")
    
    # 1. Tải và lưu Feature Extractor
    print("- Đang tải Feature Extractor...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    feature_extractor.save_pretrained(local_dir)
    
    # 2. Tải và lưu Tokenizer (Bị thiếu trước đó gây lỗi vocab.json)
    print("- Đang tải Tokenizer (Vocab)...")
    try:
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(local_dir)
    except Exception as e:
        # Nếu model base không có tokenizer CTC chuẩn, dùng AutoTokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.save_pretrained(local_dir)
    
    # 3. Tải và lưu Configuration
    print("- Đang tải Configuration...")
    config = Wav2Vec2Config.from_pretrained(model_id)
    config.save_pretrained(local_dir)
    
    # 3. Tải và lưu weights của Model cơ sở
    print("- Đang tải Model Weights (có thể mất vài phút)...")
    model = Wav2Vec2Model.from_pretrained(model_id)
    model.save_pretrained(local_dir)
    
    print(f"\nHoàn tất! Model đã được lưu tại thư mục: {os.path.abspath(local_dir)}")
    print("Bạn có thể chạy training mà không cần tải lại model từ internet nữa.")

if __name__ == "__main__":
    download_model()
