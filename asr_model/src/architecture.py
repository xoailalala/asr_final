import torch
import torch.nn as nn
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config

class VietnameseWav2Vec2CTC(nn.Module):
    def __init__(self, vocab_size, pad_token_id, pretrained_model="../models/pretrained/local_pretrained_wav2vec2"):
        super(VietnameseWav2Vec2CTC, self).__init__()
        # We load a pre-trained Wav2Vec2 model but replace the classification head
        # to match the Vietnamese vocabulary size.
        # If 'local_pretrained_wav2vec2' does not exist, you can pass "facebook/wav2vec2-base" instead
        self.model = Wav2Vec2ForCTC.from_pretrained(
            pretrained_model, 
            ctc_loss_reduction="mean", 
            pad_token_id=pad_token_id,
            vocab_size=vocab_size
        )
        
        # Freeze the feature extractor (CNN layers) to save memory and speed up training
        # as the acoustic features are largely language-independent at the lowest level.
        self.model.freeze_feature_encoder()
        
    def forward(self, input_values, labels=None):
        # Forward pass through Wav2Vec2
        outputs = self.model(input_values=input_values, labels=labels)
        return outputs

if __name__ == "__main__":
    # Test the architecture with a dummy tensor
    # Example vocab size for Vietnamese characters + CTC blank token
    dummy_vocab_size = 110 
    model = VietnameseWav2Vec2CTC(vocab_size=dummy_vocab_size)
    
    # Batch size 2, 1 second of audio at 16kHz
    dummy_input = torch.randn(2, 16000) 
    
    print("Running forward pass...")
    outputs = model(input_values=dummy_input)
    
    # logits shape should be [batch_size, sequence_length, vocab_size]
    print(f"Logits shape: {outputs.logits.shape}")
    assert outputs.logits.shape[-1] == dummy_vocab_size
    print("Architecture verified successfully!")
