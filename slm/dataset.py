import torch
from torch.utils.data import Dataset
from datasets import load_dataset


def get_pretrain_dataset(is_train=True):
   train_data = [
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0002.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0003.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0004.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0005.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0006.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0007.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0008.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0009.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0010.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0011.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0012.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0013.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0014.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0015.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0016.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0017.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0018.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0019.parquet",
      "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0020.parquet",
   ]

   val_data = [
       "https://huggingface.co/datasets/VTSNLP/vietnamese_curated_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0060.parquet"
   ]

   data_files = train_data if is_train else val_data

   return load_dataset(
      "parquet",
      data_files=data_files,
      split="train",
      streaming=True
   )


def get_sft_dataset():
   train_data = "https://huggingface.co/datasets/Phuc-HugigFace/Vietnamese-SFT-Corpus-V2/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"

   return load_dataset(
        "parquet",
        data_files=train_data,
        split="train",
        streaming=True
   )
