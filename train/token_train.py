import argparse
from slm.tokenizer import CreateToken
from slm.dataset import get_pretrain_dataset


parser = argparse.ArgumentParser()

parser.add_argument("-o", "--output", default="tokenizer.json")
parser.add_argument("-df", "--data-files", nargs="+", default=None)

args = parser.parse_args()

dataset = get_pretrain_dataset()

tokenizer = CreateToken(output_path=args.output)
tokenizer.train(dataset=dataset, files=args.data_files)
