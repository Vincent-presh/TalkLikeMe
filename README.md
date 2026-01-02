# TextLikeMe 🤖

**Train an AI to chat like you.**

TextLikeMe fine-tunes **Gemma 3 (4B)** on your WhatsApp chat history to create a personalized chatbot that mimics your conversational style. Includes a full **RLHF pipeline** to continuously improve responses based on your feedback.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ Features

- 🔒 **Privacy-first** - All training happens locally on your machine
- 🧠 **Gemma 3 4B** - State-of-the-art small language model
- ⚡ **QLoRA** - Efficient 4-bit training, works on 16GB RAM
- 💬 **Streamlit UI** - Chat interface with built-in feedback collection
- 🔄 **Full RLHF** - Reward model + PPO alignment from human preferences

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- 16GB RAM (Apple Silicon Mac or NVIDIA GPU)
- [Hugging Face account](https://huggingface.co/join) (Gemma requires access approval)

### 1. Setup
```bash
git clone https://github.com/yourusername/textlikeme.git
cd textlikeme
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Login to Hugging Face (required for Gemma)
huggingface-cli login
```

### 2. Prepare Your Data
Export your WhatsApp chats:
1. Open a WhatsApp chat → ⋮ Menu → **Export chat** → **Without media**
2. Save the `.txt` files to `data/raw/`

### 3. Run the Pipeline
```bash
# Step 1: Preprocess chats
python scripts/01_preprocess.py

# Step 2: Fine-tune (SFT)
python scripts/02_train_sft.py

# Step 3: Chat & collect feedback
streamlit run app/chatbot.py

# Step 4: Train reward model (after ~50+ preferences)
python scripts/03_train_reward.py

# Step 5: PPO alignment
python scripts/04_train_ppo.py
```

---

## 📁 Project Structure

```
textlikeme/
├── data/raw/          # Your WhatsApp .txt exports
├── data/processed/    # Generated train/val JSONL
├── configs/           # Hyperparameters (train_config.yaml)
├── src/               # Reusable Python modules
├── scripts/           # Numbered training scripts (01-04)
├── app/               # Streamlit chatbot UI
├── outputs/           # Trained model adapters
└── feedback/          # Collected human preferences
```

---

## 🔄 How RLHF Works

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Your Chats │ -> │  SFT Model  │ -> │  Chatbot UI │
└─────────────┘    └─────────────┘    └──────┬──────┘
                                             │
                                    Collect Preferences
                                             │
                                             ▼
                   ┌─────────────┐    ┌─────────────┐
                   │  PPO Model  │ <- │Reward Model │
                   └─────────────┘    └─────────────┘
```

---

## ⚙️ Configuration

Edit `configs/train_config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_id` | `google/gemma-3-4b-it` | Base model |
| `sft.num_epochs` | 3 | Training epochs |
| `sft.lora_r` | 64 | LoRA rank |
| `sft.learning_rate` | 2e-4 | Learning rate |

---

## 🛠️ Troubleshooting

**Out of memory?**
- Reduce `batch_size` in `configs/train_config.yaml`
- Use a smaller model (`google/gemma-3-1b-it`)

**Gemma access denied?**
- Accept the license at [huggingface.co/google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)
- Run `huggingface-cli login`

---

## 📄 License

MIT License - See [LICENSE](LICENSE)

---

*Built with ❤️ for privacy-conscious AI enthusiasts.*
