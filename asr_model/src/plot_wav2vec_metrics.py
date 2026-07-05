import json
import matplotlib.pyplot as plt

def plot_metrics():
    with open('../models/checkpoints/wav2vec2-vivos-vi/lr_1e-05/checkpoint-3000/trainer_state.json', 'r') as f:
        data = json.load(f)
        
    log_history = data['log_history']
    
    # Lọc data
    train_steps = []
    train_loss = []
    
    eval_steps = []
    eval_loss = []
    eval_wer = []
    
    for entry in log_history:
        if 'loss' in entry:
            train_steps.append(entry['step'])
            train_loss.append(entry['loss'])
        elif 'eval_loss' in entry:
            eval_steps.append(entry['step'])
            eval_loss.append(entry['eval_loss'])
            # Nhân với 100 để ra phần trăm
            eval_wer.append(entry['eval_wer'] * 100)
            
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = '#1f77b4'
    ax1.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', color=color, fontsize=12, fontweight='bold')
    ax1.plot(train_steps, train_loss, label='Train Loss', color=color, linestyle='--', linewidth=1.5)
    ax1.plot(eval_steps, eval_loss, label='Validation Loss', color='#2ca02c', marker='o', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='center left')

    ax2 = ax1.twinx()  
    color = '#d62728'
    ax2.set_ylabel('Word Error Rate (%)', color=color, fontsize=12, fontweight='bold')  
    ax2.plot(eval_steps, eval_wer, label='Validation WER (%)', color=color, marker='x', linewidth=2)
    
    # Ép trục Y cho WER hiển thị rõ là 100%
    ax2.set_ylim(0, 110)
    
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='center right')

    fig.tight_layout()  
    plt.title('Wav2Vec2 Training Metrics (Failure Case: WER Stuck at 100%)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    save_path = '/home/20010707/.gemini/antigravity-ide/brain/878b61ea-707e-4162-b358-121569d715f7/wav2vec_metrics.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Copy ra workspace cho user de copy
    import shutil
    shutil.copy(save_path, '../results/wav2vec_metrics.png')
    
    print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    plot_metrics()
