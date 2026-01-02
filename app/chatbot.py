#!/usr/bin/env python3
"""
Chatbot Web UI with Feedback Collection.

This app:
1. Loads the SFT model (or base model if adapter not found).
2. Allows users to chat.
3. Collects preference feedback for RLHF training.

Usage:
    streamlit run app/chatbot.py
"""
import os
import sys
import json
import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Configuration
BASE_MODEL_ID = "models/gemma-3-4b-it"  # Local path
SFT_ADAPTER_PATH = "outputs/sft-adapter"
FEEDBACK_FILE = "feedback/preferences.jsonl"

st.set_page_config(page_title="TextLikeMe Chat", page_icon="🤖", layout="centered")
st.title("🤖 TextLikeMe - Your AI Clone")


@st.cache_resource
def load_model():
    """Load model and tokenizer with caching."""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    
    # Check if SFT adapter exists
    if os.path.exists(SFT_ADAPTER_PATH):
        print(f"Loading LoRA adapter from {SFT_ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(model, SFT_ADAPTER_PATH)
        st.sidebar.success("✅ SFT Adapter Loaded")
    else:
        st.sidebar.warning("⚠️ No adapter found. Using base model.")
    
    return tokenizer, model


def save_preference(prompt: str, chosen: str, rejected: str):
    """Saves a preference pair for reward model training."""
    Path(FEEDBACK_FILE).parent.mkdir(parents=True, exist_ok=True)
    
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected
    }
    
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def generate_response(tokenizer, model, messages):
    """Generates a response given conversation history."""
    input_ids = tokenizer.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        input_ids,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )
    
    return tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)


# Load model
try:
    tokenizer, model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_user_input" not in st.session_state:
    st.session_state.last_user_input = ""
if "last_response" not in st.session_state:
    st.session_state.last_response = ""
if "alt_response" not in st.session_state:
    st.session_state.alt_response = ""

# Sidebar
st.sidebar.header("⚙️ Settings")
st.sidebar.write(f"**Model:** {BASE_MODEL_ID}")

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header("📊 Feedback Stats")
if os.path.exists(FEEDBACK_FILE):
    with open(FEEDBACK_FILE, "r") as f:
        feedback_count = sum(1 for _ in f)
    st.sidebar.write(f"Collected: **{feedback_count}** preferences")
else:
    st.sidebar.write("No feedback collected yet.")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Type your message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.last_user_input = prompt
    
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Limit context
            recent_messages = st.session_state.messages[-10:]
            
            # Generate main response
            response = generate_response(tokenizer, model, recent_messages)
            st.write(response)
            st.session_state.last_response = response
            
            # Generate alternative response for comparison
            alt_response = generate_response(tokenizer, model, recent_messages)
            st.session_state.alt_response = alt_response

    st.session_state.messages.append({"role": "assistant", "content": response})

# Feedback section (only if there's a response)
if st.session_state.last_response and st.session_state.alt_response:
    st.markdown("---")
    st.subheader("📝 Help Improve the Model")
    st.write("Which response is better?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Response A:**")
        st.info(st.session_state.last_response)
        if st.button("👍 Prefer A"):
            save_preference(
                prompt=st.session_state.last_user_input,
                chosen=st.session_state.last_response,
                rejected=st.session_state.alt_response
            )
            st.success("Thanks! Preference saved.")
            st.session_state.alt_response = ""
            st.rerun()
    
    with col2:
        st.markdown("**Response B:**")
        st.info(st.session_state.alt_response)
        if st.button("👍 Prefer B"):
            save_preference(
                prompt=st.session_state.last_user_input,
                chosen=st.session_state.alt_response,
                rejected=st.session_state.last_response
            )
            st.success("Thanks! Preference saved.")
            st.session_state.alt_response = ""
            st.rerun()
    
    if st.button("🔄 Skip / Both are similar"):
        st.session_state.alt_response = ""
        st.rerun()
