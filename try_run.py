# load tokenizer
from mgm.CLI.CLI_utils import find_pkg_resource, get_CFG_reader
from mgm.src.MicroCorpus import MicroCorpus
from mgm.src.utils import CustomUnpickler, seed_everything

seed_everything(0)  # set seed
cfg = get_CFG_reader()

from mgm.src.pickle_utils import load, CompatUnpickler

with open(find_pkg_resource("resources/MicroTokenizer.pkl"), "rb") as f:
    # tokenizer = load(f)
    unpickler = CompatUnpickler(f)
    tokenizer = unpickler.load()

# construct corpus
corpus = MicroCorpus(
        data_path='infant_data/abundance.csv',
        tokenizer=tokenizer,
        max_len=cfg.getint("construct", "max_len"),
        preprocess=True,
    )

import pandas as pd
import torch
from torch.utils.data import random_split
from mgm.src.MicroCorpus import SequenceClassificationDataset
from sklearn.preprocessing import OneHotEncoder
from transformers import (
    GPT2ForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_callback import EarlyStoppingCallback

labels = pd.read_csv('infant_data/meta_withbirth.csv', index_col=0)
labels = labels.loc[corpus.data.index]

# label encoding
le = OneHotEncoder()
labels = le.fit_transform(labels.values.reshape(-1, 1)).toarray()
labels = torch.tensor(labels.argmax(axis=1))

# packing into dataset
dataset = SequenceClassificationDataset(
    corpus[:]["input_ids"], corpus[:]["attention_mask"], labels
)

# set model config
model = GPT2ForSequenceClassification.from_pretrained(
    find_pkg_resource('resources/general_model'),
    num_labels=len(le.categories_[0]))

# set training args

training_args = {
    "learning_rate": cfg.getfloat('pretrain', 'learning_rate'),
    "do_train": True,
    "do_eval": True,
    "train_sampling_strategy": "group_by_length",
    "length_column_name": "length",
    "disable_tqdm": False,
    "lr_scheduler_type": "linear",
    "warmup_steps": cfg.getint('pretrain', 'warmup_steps'),
    "weight_decay": cfg.getfloat('pretrain', 'weight_decay'),
    "per_device_train_batch_size": cfg.getint('pretrain', 'per_device_train_batch_size'),
    "num_train_epochs": cfg.getint('pretrain', 'num_train_epochs'),
    "eval_strategy": "steps",
    "eval_steps": cfg.getint('pretrain', 'eval_steps'),
    "save_strategy": "steps",
    "save_steps": cfg.getint('pretrain', 'save_steps'),
    "logging_steps": cfg.getint('pretrain', 'logging_steps'),
    "output_dir": f'finetune_checkpoints',
    "load_best_model_at_end": True,
}

training_args = TrainingArguments(**training_args)

print(f"Start training...")
model = model.train()

split = 0.1

train_size = int(len(corpus) * (1 - split))
val_size = len(corpus) - train_size  # Ensures the sum matches the dataset length
train_set, val_set = random_split(dataset, [train_size, val_size])

callbacks = [EarlyStoppingCallback(early_stopping_patience=10)]

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_set,
    eval_dataset=val_set,
    callbacks=callbacks,
)

trainer.train()

model.cuda()
def cal_embed(input, model):
    input = {k: v.cuda() for k, v in input.items()}
    model.eval()
    embed = model(**input, output_hidden_states=True).hidden_states[-1].squeeze(0)

    # get the last token embedding as the sequence embedding
    mask = input['attention_mask'].squeeze(0)
    embed = embed[mask == 1][-1]
    return embed.detach().cpu().numpy()

labels = pd.read_csv('infant_data/meta_withbirth.csv', index_col=0)
labels = labels.loc[corpus.data.index]
embed_dict = {labels.index[i]: cal_embed(corpus[i:i+1], model) for i in range(len(corpus))}