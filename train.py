
import logging, os, random, argparse

from utils.dataloader import DataGen
from utils.preprocess import load_dataset
from utils.tf_utils import set_tf_loglevel, str2bool
from utils.callbacks import model_checkpoint

set_tf_loglevel(logging.ERROR)

import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ReduceLROnPlateau
from models.MBESNPNet import build_my_net
from configs.mbesnp_config import Config

# Random seed
seed = 42
random.seed(seed)
np.random.seed(seed)

def convert_to_python_type(obj):

    if isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: convert_to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python_type(v) for v in obj]
    else:
        return obj

def train(
    model,
    dataset,
    batch_size: int = 32, # Reduce this to 16 if there is any memory problem
    epochs: int = 60,
    loggr=None,
    name: str = "mbesnp_net",
) -> None:

    metric = "val_auc"
    checkpoint_filepath = os.path.join(os.getcwd(), "checkpoints")
    os.makedirs(checkpoint_filepath, exist_ok=True)

    data_path=os.path.join('../data/', dataset)
    X_train_scale, y_train, _, _, X_val_scale, y_val = load_dataset(path=data_path, sampling_rate=100)
    train_gen = DataGen(X_train_scale, y_train, batch_size=batch_size)
    val_gen = DataGen(X_val_scale, y_val, batch_size=batch_size)

    checkpoint = model_checkpoint(
        checkpoint_filepath,
        val_gen,
        loggr=loggr,
        monitor=metric,
        name=name,
    )

    # Early Stopping
    stop_early = tf.keras.callbacks.EarlyStopping(
        monitor=metric,
        min_delta=0.0001,
        patience=10,
        mode="max",
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor=metric,
        factor=0.5,
        patience=5,
        min_lr=0.0001,
        verbose=1
    )

    callbacks = [checkpoint, stop_early, reduce_lr]


    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
    )
    logs_path = os.path.join(os.getcwd(), "logs")
    os.makedirs(logs_path, exist_ok=True)

    with open(os.path.join(logs_path, f"{name}_{dataset}_train_logs.json"), "w") as json_file:
        history_dict = convert_to_python_type(history.history)
        json.dump(history_dict, json_file)


if __name__ == "__main__":
    """Main function to run the training of the model."""

    # Set the GPU to allocate only used memory at runtime.
    gpu_devices = tf.config.experimental.list_physical_devices('GPU')
    for device in gpu_devices:
        print(device)
        tf.config.experimental.set_memory_growth(device, True)

    # Args parser
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, default = Config().dataset, help="Choose ptbxl/cpsc/chapman dataset"
    )
    parser.add_argument(
        "--model",type=str,default="mbesnp_net",help="model_name",
    )
    parser.add_argument(
        "--batchsize", type=int, default=32, help="Batch size"
    )
    parser.add_argument(
        "--epochs", type=int, default=40, help="Number of epochs"
    )
    parser.add_argument(
        "--loggr", type=str2bool, default=False, help="Enable wandb logging"
    )
    args = parser.parse_args()

    if args.dataset == "ptbxl":
        model = build_my_net(Config(),classes=5) # 5 classes
    elif args.dataset == "cpsc":
        model = build_my_net(Config(),classes=9) # 9 classes
    elif args.dataset == "chapman":
        model = build_my_net(Config(),classes=4) # 4 classes

    if args.loggr:
        import wandb

        wandb = wandb.init(
            project="MBESNP-Net",
            name=args.model,
            notes=f"Model: {args.model} with batch size: {args.batchsize} and epochs: {args.epochs}",
            save_code=True,
        )
        logger = wandb
    else:
        logger = None

    train(
        model,
        dataset=args.dataset,
        batch_size=args.batchsize,
        epochs=args.epochs,
        loggr=logger,
        name=args.model,
    )
