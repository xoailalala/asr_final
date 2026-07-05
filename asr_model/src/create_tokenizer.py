import json
import os
from datasets import load_from_disk
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor
import re

def main():
    print("Đang đọc tập dữ liệu VIVOS để tạo bộ từ điển (Vocabulary)...")
    dataset = load_from_disk("../data/local_vivos_dataset")
    
    # Hàm làm sạch text giống trong dataset.py
    chars_to_ignore_regex = '[\,\?\.\!\-\;\:\"\“\%\‘\”\]]'
    def remove_special_characters(batch):
        batch["sentence"] = re.sub(chars_to_ignore_regex, '', batch["sentence"]).lower()
        return batch

    dataset = dataset.map(remove_special_characters)
    
    # Trích xuất tất cả các ký tự xuất hiện trong dataset
    def extract_all_chars(batch):
        all_text = " ".join(batch["sentence"])
        vocab = list(set(all_text))
        return {"vocab": [vocab]}

    vocab_train = dataset["train"].map(extract_all_chars, batched=True, batch_size=-1, keep_in_memory=True, remove_columns=dataset["train"].column_names)
    vocab_test = dataset["test"].map(extract_all_chars, batched=True, batch_size=-1, keep_in_memory=True, remove_columns=dataset["test"].column_names)

    vocab_list = list(set(vocab_train["vocab"][0]) | set(vocab_test["vocab"][0]))
    vocab_dict = {v: k for k, v in enumerate(sorted(vocab_list))}
    
    # Xử lý ký tự đặc biệt cho Wav2Vec2
    if " " in vocab_dict:
        vocab_dict["|"] = vocab_dict[" "]
        del vocab_dict[" "]
    else:
        vocab_dict["|"] = len(vocab_dict)

    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)
    
    # Lưu vocab ra file
    local_dir = "../models/pretrained/local_pretrained_wav2vec2"
    os.makedirs(local_dir, exist_ok=True)
    vocab_path = os.path.join(local_dir, "vocab.json")
    
    with open(vocab_path, 'w', encoding="utf-8") as vocab_file:
        json.dump(vocab_dict, vocab_file, ensure_ascii=False)
        
    print(f"Đã tạo file vocab.json với {len(vocab_dict)} ký tự tiếng Việt.")
    
    # Khởi tạo Tokenizer từ file vocab vừa tạo
    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path, 
        unk_token="[UNK]", 
        pad_token="[PAD]", 
        word_delimiter_token="|"
    )
    tokenizer.save_pretrained(local_dir)
    print("Đã lưu Tokenizer vào thư mục local_pretrained_wav2vec2.")
    
    # Gom FeatureExtractor và Tokenizer thành Processor
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(local_dir)
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    processor.save_pretrained(local_dir)
    print("Hoàn tất kết hợp Processor! Bạn đã có thể chạy train.py.")

if __name__ == "__main__":
    main()
