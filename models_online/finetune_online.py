import logging
import numpy as np
import torch
import wandb
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from buffer.buffer import ProtoBuffer
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from utils_online.gradient_reweighting import (
    apply_gradient_reweighting,
    init_gradient_reweight_state,
    use_gradient_reweighting,
)
from utils_online.inc_net_online import IncrementalNetOnline
from utils_online.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler

num_workers = 8


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)

        self._network = IncrementalNetOnline(args, True)
        self._network.update_fc(self.args["nb_classes"])

        self.batch_size = args["batch_size"]
        self.train_epochs = args.get("tuned_epoch", args.get("init_epoch", 1))
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0
        self.optimizer_weight_decay = args.get("init_weight_decay", self.weight_decay)
        self.recab_coef = args.get("recab_coef", 0)
        self.retrieve_size = args.get("retrieve_size", args["nb_classes"])
        self.gradient_mode = args.get("gradient_rw", "none")
        self.linear_probe = args.get("linear_probe", bool(args.get("freeze", False)))
        self.gradient_scope = args.get(
            "gradient_scope",
            "classifier" if self.linear_probe else "trainable",
        )
        self.args = args
        self.step = 1
        self.optim = None
        self.grad_reweight_state = init_gradient_reweight_state()

        self._configure_trainable_parameters()

        self.buffer = ProtoBuffer(
            max_size=args["nb_classes"],
            shape=(self._network.feature_dim,),
            device=self._device,
        )

        total_params = sum(p.numel() for p in self._network.parameters())
        trainable_params = sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        logging.info(f"{total_params:,} total parameters.")
        logging.info(f"{trainable_params:,} trainable parameters.")

    def _configure_trainable_parameters(self):
        freeze_cfg = self.args.get("freeze", False)

        if self.linear_probe:
            for param in self._network.backbone.parameters():
                param.requires_grad = False
            for param in self._network.fc.parameters():
                param.requires_grad = True
            return

        if isinstance(freeze_cfg, (list, tuple)):
            for name, param in self._network.backbone.named_parameters():
                if name.startswith(tuple(freeze_cfg)):
                    param.requires_grad = False

    def _reweight_filter(self, name, param):
        if not param.requires_grad:
            return False
        if self.gradient_scope == "classifier":
            return name.startswith("fc")
        return True

    def _mask_logits(self, logits, active_classes):
        active_classes = active_classes.long()
        active_classes = active_classes[
            (active_classes >= 0) & (active_classes < logits.size(1))
        ].unique()
        if active_classes.numel() == 0:
            return logits

        inactive_mask = torch.ones(logits.size(1), dtype=torch.bool, device=logits.device)
        inactive_mask[active_classes] = False
        logits[:, inactive_mask] = float("-inf")
        return logits

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager, **kwargs):
        self._cur_task += 1
        n_tasks = kwargs.get("n_tasks", 10)

        if self.args["blurry"]:
            self._total_classes = self.args["nb_classes"]
            train_dataset = data_manager.get_dataset(
                np.arange(0, self._total_classes), source="train", mode="train"
            )
            test_dataset = data_manager.get_dataset(
                np.arange(0, self._total_classes), source="test", mode="test"
            )
        else:
            self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
            logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))
            train_dataset = data_manager.get_dataset(
                np.arange(self._known_classes, self._total_classes),
                source="train",
                mode="train",
            )
            test_dataset = data_manager.get_dataset(
                np.arange(0, self._total_classes), source="test", mode="test"
            )

        self.test_dataset = test_dataset
        self.train_dataset = train_dataset

        if self.args["blurry"]:
            self.train_dataset = IndexedDataset(self.train_dataset)
            self.train_sampler = OnlineSampler(
                self.train_dataset, n_tasks, 10, 50, self.args["seed"], False, 1
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=self.train_sampler,
                num_workers=num_workers,
                pin_memory=True,
            )
            self.test_loader = DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
            self.train_sampler.set_task(self._cur_task)
        else:
            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=num_workers,
            )
            self.test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
            )

        self.data_manager = data_manager

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)

        self._train(self.train_loader, self.test_loader)

        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        if self._cur_task == 0:
            params = [param for param in self._network.parameters() if param.requires_grad]
            if self.args["optimizer"] == "sgd":
                self.optim = optim.SGD(
                    params,
                    momentum=0.9,
                    lr=self.init_lr,
                    weight_decay=self.optimizer_weight_decay,
                )
            elif self.args["optimizer"] == "adam":
                self.optim = optim.Adam(
                    params,
                    lr=self.init_lr,
                    weight_decay=self.optimizer_weight_decay,
                )
            elif self.args["optimizer"] == "adamw":
                self.optim = optim.AdamW(
                    params,
                    lr=self.init_lr,
                    weight_decay=self.optimizer_weight_decay,
                )
            else:
                raise NotImplementedError("Unsupported optimizer {}".format(self.args["optimizer"]))

        self._init_train(train_loader, test_loader)

    def _init_train(self, train_loader, test_loader):
        prog_bar = tqdm(range(self.train_epochs))

        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0

            for _, inputs, targets in train_loader:
                inputs = inputs.to(self._device)
                targets = targets.to(self._device)

                output = self._network(inputs)
                logits = output["logits"][:, : self._total_classes]
                features = output["features"]

                present = targets.unique().to(self._device)
                logits = self._mask_logits(logits, present)

                mem_y, mem_f = self.buffer.random_retrieve_f(n_imgs=self.retrieve_size)
                loss_recab = torch.tensor(0.0, device=self._device)

                if len(mem_y) > 0 and self.recab_coef > 0:
                    mem_y = mem_y.long()
                    valid_mem = (mem_y >= 0) & (mem_y < self._total_classes)
                    if valid_mem.any():
                        mem_y = mem_y[valid_mem]
                        mem_f = mem_f[valid_mem]
                        logits_ori = self._network.fc(mem_f)[:, : self._total_classes]
                        logits_ori = self._mask_logits(logits_ori, mem_y.unique())
                        loss_recab = F.cross_entropy(logits_ori, mem_y).mean()

                loss = F.cross_entropy(logits, targets.long()).mean() + self.recab_coef * loss_recab

                self.optim.zero_grad()
                loss.backward()

                if use_gradient_reweighting(self.gradient_mode):
                    reweight_logs = apply_gradient_reweighting(
                        self._network.named_parameters(),
                        self.grad_reweight_state,
                        self.gradient_mode,
                        step=self.step,
                        hypergrad_lr=self.args.get("hypergrad_lr3", 0.0),
                        clamp=self.args.get("clamp", 1000.0),
                        eta_plus=self.args.get("rprop_eta_plus", 1.2),
                        eta_minus=self.args.get("rprop_eta_minus", 0.5),
                        min_weight=self.args.get("grad_weight_min", 1e-3),
                        filter_fn=self._reweight_filter,
                    )
                    if reweight_logs:
                        wandb.log({**reweight_logs, "step": self.step})

                self.optim.step()

                self.buffer.update(
                    queries=None,
                    keys=None,
                    values=None,
                    labels=targets.detach(),
                    features=features.detach(),
                )

                wandb.log(
                    {
                        "loss": loss.item(),
                        "loss_recab": loss_recab.item(),
                        "step": self.step,
                    }
                )

                self.step += 1
                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if self.args["blurry"]:
                _, _, _, mem_y, _, _ = self.buffer.random_retrieve(n_imgs=self.args["nb_classes"])
                test_sampler = OnlineTestSampler(self.test_dataset, mem_y.unique())
                test_loader = DataLoader(
                    self.test_dataset,
                    batch_size=self.batch_size,
                    sampler=test_sampler,
                    num_workers=num_workers,
                )
                self.test_loader = test_loader

            if (epoch + 1) % 5 == 0 or epoch == self.train_epochs - 1:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.train_epochs,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.train_epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs)["logits"][:, : self._total_classes]
            predicts = torch.topk(
                outputs, k=self.topk, dim=1, largest=True, sorted=True
            )[1]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        if len(y_pred) == 0:
            return np.empty((0, self.topk), dtype=np.int64), np.empty((0,), dtype=np.int64)
        return np.concatenate(y_pred), np.concatenate(y_true)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs)["logits"][:, : self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        if total == 0:
            return 0.0
        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)
