import os
import csv

def save_metrics(path, step, train_loss, val_loss, lr):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if os.path.getsize(path) == 0:
            writer.writerow([
                "step",
                "train_loss",
                "val_loss",
                "learning_rate"
            ])

        writer.writerow([
            step,
            train_loss,
            val_loss,
            lr
        ])
