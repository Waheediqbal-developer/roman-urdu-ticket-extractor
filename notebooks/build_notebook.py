"""Builds notebooks/train_kaggle.ipynb (run: python notebooks/build_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
cells = [
md("""# Roman-Urdu repair tickets → JSON: LoRA fine-tune of Qwen2.5-0.5B

Runs on a free Kaggle GPU (T4). **Before running:** Settings → Accelerator **GPU T4 x2**, Internet **on**;
Add-ons → Secrets → add **HF_TOKEN** (a Hugging Face *write* token) to publish the model.

Steps: get data → score baselines (base 0.5B zero-shot, base 0.5B few-shot, Qwen2.5-7B few-shot)
→ LoRA fine-tune 0.5B → score it → push the model and a GGUF copy to the Hugging Face Hub."""),
code("""!pip -q install -U "transformers>=4.46" "peft>=0.13" "trl>=0.12" "accelerate>=1.0" bitsandbytes datasets
!rm -rf repo && git clone -q --depth 1 https://github.com/Waheediqbal-developer/roman-urdu-ticket-extractor repo
import sys; sys.path.insert(0, "repo/src")"""),
code("""import os; os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # one GPU is plenty; avoids multi-GPU wrapping in the trainer
import json, random, time, torch
from schema import SYSTEM_PROMPT, KEYS
from evaluate import score, report

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
BIG = "Qwen/Qwen2.5-7B-Instruct"
HUB_REPO = "Waheed007/qwen2.5-0.5b-roman-urdu-tickets"
OUT = "/kaggle/working"
try:  # log in early: faster, non-rate-limited model downloads
    from kaggle_secrets import UserSecretsClient
    from huggingface_hub import login
    login(token=UserSecretsClient().get_secret("HF_TOKEN"))
except Exception as e:
    print("HF login skipped:", e)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
train, val, test = load("repo/data/train.jsonl"), load("repo/data/val.jsonl"), load("repo/data/test.jsonl")
print(len(train), len(val), len(test), torch.cuda.get_device_name(0))"""),
md("## Inference and scoring helpers"),
code("""from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# three training examples shown to the base models in their prompt (few-shot); never test data
random.seed(0)
SHOTS = random.sample(train, 3)

def prompt_messages(text, shots=None):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots or []:
        msgs += [{"role": "user", "content": s["messages"][1]["content"]}, {"role": "assistant", "content": s["messages"][2]["content"]}]
    return msgs + [{"role": "user", "content": text}]

@torch.no_grad()
def predict(model, tok, texts, shots=None, bs=16, max_new=180):
    tok.padding_side = "left"
    outs, t0 = [], time.time()
    for i in range(0, len(texts), bs):
        batch = [tok.apply_chat_template(prompt_messages(t, shots), tokenize=False, add_generation_prompt=True) for t in texts[i:i+bs]]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs, (time.time() - t0) / len(texts)

RESULTS = {}
def run(name, model, tok, shots=None):
    for split, data in [("test", test), ("val", val)]:
        preds, sec = predict(model, tok, [d["text"] if "text" in d else d["messages"][1]["content"] for d in data], shots)
        r = score([d["label"] for d in data], preds, [d.get("lang", "test") for d in data])
        r["sec_per_example"] = sec
        RESULTS[f"{name}/{split}"] = r
        report(f"{name} [{split}]", r)
        with open(f"{OUT}/preds_{name}_{split}.jsonl", "w", encoding="utf-8") as f:
            for d, p in zip(data, preds): f.write(json.dumps({"text": (d["text"] if "text" in d else d["messages"][1]["content"]), "pred": p, "label": d["label"]}, ensure_ascii=False) + "\\n")
    json.dump(RESULTS, open(f"{OUT}/results.json", "w"), indent=2)"""),
md("## Baselines"),
code("""tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="cuda:0")
run("base-0.5b-zero-shot", base, tok)
run("base-0.5b-few-shot", base, tok, SHOTS)
del base; torch.cuda.empty_cache()"""),
code("""big_tok = AutoTokenizer.from_pretrained(BIG)
big = AutoModelForCausalLM.from_pretrained(BIG, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"))
run("qwen2.5-7b-few-shot", big, big_tok, SHOTS)
del big; torch.cuda.empty_cache()"""),
md("## LoRA fine-tune (loss on the JSON answer only)"),
code("""from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

def to_pc(d):  # prompt-completion format: the loss covers only the assistant's JSON
    m = d["messages"]
    return {"prompt": m[:2], "completion": [m[2]]}

ds_train = Dataset.from_list([to_pc(d) for d in train])
ds_val = Dataset.from_list([to_pc(d) for d in val])
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, device_map="cuda:0")
cfg = SFTConfig(
    output_dir=f"{OUT}/lora", num_train_epochs=3, per_device_train_batch_size=16, gradient_accumulation_steps=1,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0,
    fp16=True, bf16=False, logging_steps=20, eval_strategy="epoch", save_strategy="no", report_to="none",
    max_length=512, completion_only_loss=True, seed=7)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds_train, eval_dataset=ds_val, processing_class=tok, peft_config=lora)
t0 = time.time(); trainer.train(); train_min = (time.time() - t0) / 60
print(f"trained in {train_min:.1f} min; trainable params:"); trainer.model.print_trainable_parameters()
RESULTS["training"] = {"minutes": train_min, "log": trainer.state.log_history}"""),
code("""ft = trainer.model.merge_and_unload().half().eval()
run("finetuned-0.5b", ft, tok)
ft.save_pretrained(f"{OUT}/merged"); tok.save_pretrained(f"{OUT}/merged")"""),
md("## Summary"),
code("""rows = [(k.split("/")[0], v) for k, v in RESULTS.items() if k.endswith("/test")]
print(f"{'model (hand-written test set)':32} {'JSON':>6} {'exact':>7} {'fields':>7} {'issuesF1':>9} {'s/ex':>6}")
for name, r in rows:
    print(f"{name:32} {r['json_valid']:6.0%} {r['exact_match']:7.0%} {r['mean_field_accuracy']:7.1%} {r['issues_f1']:9.3f} {r['sec_per_example']:6.2f}")"""),
md("## Publish to the Hugging Face Hub (model + GGUF for the demo)"),
code("""from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, login
login(token=UserSecretsClient().get_secret("HF_TOKEN"))
api = HfApi()
api.create_repo(HUB_REPO, exist_ok=True)
api.upload_folder(folder_path=f"{OUT}/merged", repo_id=HUB_REPO, commit_message="Fine-tuned model")
api.upload_file(path_or_fileobj=f"{OUT}/results.json", path_in_repo="results.json", repo_id=HUB_REPO)
print("https://huggingface.co/" + HUB_REPO)"""),
code("""# GGUF (8-bit) copy for a small CPU server; no compilation needed for q8_0
# llama.cpp's requirements file pins transformers 4.x, which cannot read a tokenizer saved by transformers 5,
# so install only the converter's own package and keep the libraries already here
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && pip -q install sentencepiece ./llama.cpp/gguf-py
!python llama.cpp/convert_hf_to_gguf.py {OUT}/merged --outtype q8_0 --outfile {OUT}/tickets-q8_0.gguf
assert os.path.isfile(f"{OUT}/tickets-q8_0.gguf"), "GGUF conversion failed; see the output above"
api.upload_file(path_or_fileobj=f"{OUT}/tickets-q8_0.gguf", path_in_repo="tickets-q8_0.gguf", repo_id=HUB_REPO)
print("done")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
out = Path(__file__).with_name("train_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out)

gguf_cells = [
md("""# GGUF export of the published model (CPU, about 5 minutes)

Converts **Waheed007/qwen2.5-0.5b-roman-urdu-tickets** to an 8-bit GGUF file for a small CPU server and uploads it
to the same repo. No GPU needed. **Before running:** Internet **on**, and the **HF_TOKEN** secret attached."""),
code("""import os
from kaggle_secrets import UserSecretsClient
from huggingface_hub import HfApi, login, snapshot_download
HUB_REPO = "Waheed007/qwen2.5-0.5b-roman-urdu-tickets"
OUT = "/kaggle/working"
login(token=UserSecretsClient().get_secret("HF_TOKEN"))
snapshot_download(HUB_REPO, local_dir=f"{OUT}/merged", allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
print(sorted(os.listdir(f"{OUT}/merged")))"""),
code("""# install only the converter's package: llama.cpp's requirements file would downgrade transformers
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && pip -q install sentencepiece ./llama.cpp/gguf-py
!python llama.cpp/convert_hf_to_gguf.py {OUT}/merged --outtype q8_0 --outfile {OUT}/tickets-q8_0.gguf
assert os.path.isfile(f"{OUT}/tickets-q8_0.gguf"), "GGUF conversion failed; see the output above"
HfApi().upload_file(path_or_fileobj=f"{OUT}/tickets-q8_0.gguf", path_in_repo="tickets-q8_0.gguf", repo_id=HUB_REPO)
print(f"done: {os.path.getsize(f'{OUT}/tickets-q8_0.gguf') / 1e6:.0f} MB uploaded to https://huggingface.co/{HUB_REPO}")"""),
]
gnb = nbf.v4.new_notebook(cells=gguf_cells, metadata=nb.metadata)
gout = Path(__file__).with_name("gguf_kaggle.ipynb")
nbf.write(gnb, gout)
print("wrote", gout)
