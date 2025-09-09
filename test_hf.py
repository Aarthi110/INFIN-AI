from huggingface_hub import InferenceClient

HF_TOKEN = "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"  # put your token here
MODEL = "ibm-granite/granite-speech-3.2-8b"  # use a reliable free model

client = InferenceClient(token=HF_TOKEN)

prompt = "Rewrite this text in a suspenseful tone:\n\nThe sun was setting over the hills."

resp = client.post(
    json={"inputs": prompt, "parameters": {"max_new_tokens": 128}},
    model=MODEL,
    timeout=60
)

print(resp.json())
