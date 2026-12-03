import os
import sys
import argparse
from tokenizers import Tokenizer
from slm.tokenizer import CreateToken
from slm.dataset import get_pretrain_dataset


def is_valid_tokenizer(path: str) -> bool:
    if not os.path.isfile(path):
        return False
        
    try:
        Tokenizer.from_file(path)
    except Exception as e:
        print(f"Invalid tokenizer file '{path}': {e}")
        return False
        
    return True


parser = argparse.ArgumentParser()

parser.add_argument("-o", "--output", default="tokenizer.json")
parser.add_argument("-df", "--data-files", nargs="+", default=None)

args = parser.parse_args()
dir_path = os.path.dirname(args.output)
if dir_path:
    os.makedirs(dir_path, exist_ok=True)
    
if is_valid_tokenizer(args.output):
    print("Valid tokenizer file found.")
    sys.exit(0)
dataset = get_pretrain_dataset()

tokenizer = CreateToken(output_path=args.output)
tokenizer.train(dataset=dataset, files=args.data_files)
