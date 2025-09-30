from Load_Model import load_model
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from training import interact
model_path = "../Models"
model_name = "microsoft/DialoGPT-small"#input("Enter the model name: ")


tokenizer, model = load_model(model_name, model_path)

chat_history_ids = None
print("🤖 TermTalk ready! Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    tokenizer.pad_token = tokenizer.eos_token

    response = interact(model, tokenizer, user_input, chat_history_ids)
    print("Bot:", response)
