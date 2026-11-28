import argparse
from slm.tokenizer import CreateToken
from slm.dataset import get_pretrain_dataset

parser = argparse.ArgumentParser()

parser.add_argument("-op", "--output-path", default="tokenizer.json")
parser.add_argument("-f", "--files", nargs="+", default=None)

args = parser.parse_args()

dataset = get_pretrain_dataset()

tokenizer = CreateToken(output_path=args.output_path)
tokenizer.train(dataset=dataset, files=args.files)
