
import argparse
import os
import json
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score

from utils.dataloader import DataGen
from utils.preprocess import load_dataset
from utils.metrics import Metrics, AUC, metric_summary
from models.MBESNPNet import build_my_net
from configs.mbesnp_config import Config

def test(
    model,
    dataset,
    batch_size: int = 32,
    name: str = "mbesnp_net"
) -> None:

    data_path = os.path.join('../data/', dataset)
    _, _, X_test_scale, y_test, _, _ = load_dataset(path=data_path, sampling_rate=100)
    test_gen = DataGen(X_test_scale, y_test, batch_size=batch_size)

    pred_all = []
    gt_all = []

    for X, y in tqdm(test_gen, desc="Testing Model"):
        pred = model.predict(X, verbose=0)
        pred_all.extend(pred.tolist())
        gt_all.extend(y.tolist())

    pred_all, gt_all = np.array(pred_all), np.array(gt_all)
    roc_score = roc_auc_score(gt_all, pred_all, average="macro")
    acc, mean_acc = Metrics(gt_all, pred_all)
    class_auc = AUC(gt_all, pred_all)
    summary = metric_summary(gt_all, pred_all)


    print(f"class wise accuracy: {acc}")
    print(f"accuracy: {mean_acc}")
    print(f"roc_score : {roc_score}")
    print(f"class wise AUC : {class_auc}")
    print(f"F1 score (Max): {summary[0]}")
    print(f"class wise precision, recall, f1 score : {summary}")

    logs = dict()
    logs["roc_score"] = roc_score
    logs["mean_acc"] = mean_acc
    logs["accuracy"] = acc
    logs["class_auc"] = class_auc
    logs["F1 score (Max)"] = summary[0]
    logs["class_precision_recall_f1"] = summary
    logs_path = os.path.join(os.getcwd(), "logs")
    os.makedirs(logs_path, exist_ok=True)

    with open(os.path.join(logs_path, f"{name}_test_logs.json"), "w") as json_file:
        json.dump(logs, json_file)

if __name__ == "__main__":
    """Main function to test the trained model."""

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
    args = parser.parse_args()

    if args.dataset == "ptbxl":
        model = build_my_net(Config(), classes=5)  # 5 classes
    elif args.dataset == "cpsc":
        model = build_my_net(Config(), classes=9)  # 9 classes
    elif args.dataset == "chapman":
        model = build_my_net(Config(), classes=4)  # 4 classes

    path_weights = os.path.join(os.getcwd(), "checkpoints", f"{args.model}_{args.dataset}_weights.h5")
    model.load_weights(path_weights)

    test(model, dataset=args.dataset, batch_size=args.batchsize, name=args.model)
