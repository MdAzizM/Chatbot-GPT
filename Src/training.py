#from transformers import AutoModelForCausalLM, AutoTokenizer

def interact(model, tokenizer, user_input, chat_history_ids=None):

    inputs = tokenizer(user_input + tokenizer.eos_token, return_tensors='pt', padding=True)

    new_input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Concatenate with chat history if available
    if chat_history_ids is not None:
        bot_input_ids = torch.cat([chat_history_ids, new_input_ids], dim=-1)
        attention_mask = torch.cat([
            torch.ones_like(chat_history_ids),  # history is all real tokens
            attention_mask
        ], dim=-1)
    else:
        bot_input_ids = new_input_ids


    chat_history_ids = model.generate(
        input_ids=bot_input_ids,
        attention_mask=inputs["attention_mask"],
        pad_token_id=tokenizer.eos_token_id
    )
    response = tokenizer.decode(
        chat_history_ids[0, bot_input_ids.shape[-1]:],  # Proper slicing
        skip_special_tokens=True
    )
    return response