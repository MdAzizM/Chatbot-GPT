import os 
from transformers import AutoModelForCausalLM, AutoTokenizer



def load_model(model_name, model_path):
    print("Checking model '{}'...".format(model_name))
    if not os.path.exists(model_path):
        print(f"📥 Model not found in '{model_path}'. Downloading...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer.save_pretrained(model_path)
        model.save_pretrained(model_path)
        print(f"✅ Downloaded model saved to '{model_path}'")
        return tokenizer, model
    else:
        print(f"✅ Model already exists in '{model_path}'")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        return tokenizer, model
