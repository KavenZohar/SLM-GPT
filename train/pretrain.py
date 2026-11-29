import os
import json
import argparse
import torch
import torch.nn.functional as F
from slm.gpt import GPT
from slm.dataset import get_pretrain_dataset
from slm.tokenizer import LoadTokenizerFromFile

BLOCK_SIZE_DEFAULT = 256
EMBED_DIM_DEFAULT = 128
NUM_HEADS_DEFAULT = 4
NUM_LAYERS_DEFAULT = 4
FFN_MULTIPLIER_DEFAULT = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def get_epoch_batches(dataset, tokenizer, block_size, batch_size=16, state=None):

    buffer = state["buffer"] if state else []
    batch_x, batch_y = [], []

    if state:
       dataset.load_state_dict(state["dataset_state"])

    def process_buffer():

        nonlocal buffer, batch_x, batch_y

        while len(buffer) >= block_size + 1:

            chunk = buffer[:block_size + 1]
            buffer = buffer[block_size:]

            batch_x.append(chunk[:-1])
            batch_y.append(chunk[1:])

            if len(batch_x) == batch_size:

                yield (
                    torch.tensor(batch_x, dtype=torch.long).to(DEVICE),
                    torch.tensor(batch_y, dtype=torch.long).to(DEVICE),
                    {
                        "dataset_state": dataset.state_dict(),
                        "buffer": buffer.copy()
                    }
                )

                batch_x, batch_y = [], []

    yield from process_buffer()

    for sample in dataset:

        text = sample.get("text", "")
        if not text:
           continue

        ids = [tokenizer.get_bos_id()] + tokenizer.encode(text) + [tokenizer.get_eos_id()]
        buffer += ids

        yield from process_buffer()

    if batch_x:
        yield (
            torch.tensor(batch_x, dtype=torch.long).to(DEVICE),
            torch.tensor(batch_y, dtype=torch.long).to(DEVICE),
            {
                "dataset_state": dataset.state_dict(),
                "buffer": []
            }
        )


parser = argparse.ArgumentParser()

parser.add_argument("-bs", "--block-size", type=int, default=BLOCK_SIZE_DEFAULT)
parser.add_argument("-ed", "--embed-dim", type=int, default=EMBED_DIM_DEFAULT)
parser.add_argument("-nh", "--num-heads", type=int, default=NUM_HEADS_DEFAULT)
parser.add_argument("-nl", "--num-layers", type=int, default=NUM_LAYERS_DEFAULT)
parser.add_argument("-tf", "--tokenizer-file", required=True)
parser.add_argument("-e", "--epochs", type=int, required=True)
parser.add_argument("-fm", "--ffn-multiplier", type=int, default=FFN_MULTIPLIER_DEFAULT)

args = parser.parse_args()

tokenizer = LoadTokenizerFromFile(args.tokenizer_file)
VOCAB_SIZE = tokenizer.get_vocab_size()

print(f"""\
+-------------------------------+
|    SLM is starting traing     |
+-------------------------------+
Vocab size: {VOCAB_SIZE}
Block size: {args.block_size}
Embed dim : {args.embed_dim}
Num heads : {args.num_heads}
Num layers: {args.num_layers}
+-------------------------------+""")


print("### Check cache...")

os.makedirs("checkpoint", exist_ok=True)
os.makedirs(".slm_cache", exist_ok=True)

CHECKPOINT_PATH = os.path.join("checkpoint", "train.pt")
CACHE_PATH = os.path.join(".slm_cache", "cache.json")

if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        CACHE = json.load(f)
        
    CHECKPOINT_PATH = os.path.join("checkpoint", CACHE["next_train"])
        

print("### Creating GPT...")

CONFIG = {
    "vocab_size": VOCAB_SIZE,
    "block_size": args.block_size,
    "embed_dim": args.embed_dim,
    "num_heads": args.num_heads,
    "num_layers": args.num_layers,
    "ffn_multiplier": args.ffn_multiplier
}

CHECKPOINT = None

if os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    
    CONFIG = CHECKPOINT["config"]

model = GPT(**CONFIG)
model.to(DEVICE)

if CHECKPOINT is not None:
    model.load_state_dict(
        CHECKPOINT["model_state_dict"]
    )
    
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=200000,
    eta_min=0.00001

)
    
if CHECKPOINT is not None:
    optimizer.load_state_dict(CHECKPOINT["optimizer_state_dict"])
    scheduler.load_state_dict(CHECKPOINT["scheduler_state_dict"])


print("### Loading dataset...")
dataset = get_pretrain_dataset()

print("### Starting traing...")
model.train()

num_epochs = CHECKPOINT["num_epochs"] if CHECKPOINT is not None else args.epochs
step = CHECKPOINT["step"] if CHECKPOINT is not None else 0
epoch = CHECKPOINT["epoch"] if CHECKPOINT is not None else 0
state = CHECKPOINT["dataset_state"] if CHECKPOINT else None

while True:
    
   if epoch >= num_epochs:
        break

   for x, y, dataset_state in get_epoch_batches(dataset, tokenizer=tokenizer, block_size=CONFIG["block_size"], state=state):

       logits = model(x)

       loss = F.cross_entropy(
           logits.reshape(-1, VOCAB_SIZE),
           y.reshape(-1)
       )

       optimizer.zero_grad()
       loss.backward()
       optimizer.step()

       step += 1
       last_loss = loss.item()

       print(
           f"\rEpoch: {epoch} | Step: {step} | Loss: {loss.item():.4f}",
           end="",
           flush=True
       )

       if step % 500 == 0:
           train_name = f"train_{step}.pt"
           
           torch.save(
               {
                   "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "scheduler_state_dict": scheduler.state_dict(),
                   "config": CONFIG,
                   "dataset_state": dataset_state,
                   "step": step,
                   "num_epochs": num_epochs,
                   "epoch": epoch,
                   "loss": loss.item()
                },
                os.path.join("checkpoint", train_name)
           )
            
           with open(CACHE_PATH, "w", encoding="utf-8") as f:
               json.dump(
                   {
                       "next_train": train_name,
                   },
                   f,
                   indent=4,
                   ensure_ascii=False
               )
               
            
   epoch += 1
   state = None


torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": CONFIG,
        "step": step,
        "num_epochs": num_epochs,
        "epoch": epoch
    },
    os.path.join("checkpoint", "SLM.pt"),
)

print("Done!")
