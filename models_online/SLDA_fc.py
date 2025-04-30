import logging
import numpy as np
import torch
import wandb
from torch import nn
from torch.serialization import load
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils_online.inc_net_online import IncrementalNetOnline
from utils_online.si_blurry import IndexedDataset, OnlineSampler, OnlineTestSampler
from models.base import BaseLearner
from utils.toolkit import target2onehot, tensor2numpy

num_workers = 8

class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self._network = IncrementalNetOnline(args, True)
        self._network.fc = self._network.generate_fc(768, args['nb_classes'])
        self.args = args
        self.batch_size = args["batch_size"]
        self.recab_coef = args["recab_coef"]
        self.init_lr = args["init_lr"]
        self.classes_seen = torch.tensor([]).to(self._device)
        self.step = 0
        
        self.grad_weight = {}
        self.old_grad = {}
        self.m = {}
        self.v = {}
        self.beta1 = 0.9
        self.beta2 = 0.999
        
        if self.args['freeze']:
            for p in self._network.parameters():
                p.requires_grad = False
            for p in self._network.fc.parameters():
                p.requires_grad = True
        
        self.num_classes = args['nb_classes']
        self.test_batch_size = 1024
        self.shrinkage_param = 1e-4
        self.streaming_update_sigma = True

        # setup weights for SLDA
        self.input_shape = 768
        self.muK = torch.zeros((self.num_classes , self.input_shape)).to(self._device)
        self.cK = torch.zeros(self.num_classes ).to(self._device)
        self.Sigma = torch.ones((self.input_shape, self.input_shape)).to(self._device)
        self.num_updates = 0
        self.Lambda = torch.zeros_like(self.Sigma).to(self._device)
        self.prev_num_updates = -1

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager, **kwargs):
        n_tasks = kwargs.get('n_tasks', 10)
        self._cur_task += 1
        if self.args['blurry']:
            self._total_classes = self.args['nb_classes']
            train_dataset = data_manager.get_dataset(np.arange(0, self._total_classes),source="train", mode="train")
            test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        else:
            self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
            # self._network.update_fc(self._total_classes)
            logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

            train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),source="train", mode="train")
            test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
        self.test_dataset = test_dataset
        self.train_dataset = train_dataset
        if self.args['blurry']:
            test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
            
            self.train_dataset = IndexedDataset(self.train_dataset)
            self.train_sampler = OnlineSampler(self.train_dataset, n_tasks, 10, 50, self.args['seed'], False, 1)
            self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, sampler=self.train_sampler, num_workers=num_workers, pin_memory=True)
            
            self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
            self.train_sampler.set_task(self._cur_task)
        else:
            self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
            test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test" )
            self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
            
        self.data_manager = data_manager

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)
        if self._cur_task == 0:
            if self.args["optimizer"] == "sgd":
                self.optim = optim.SGD(
                    self._network.parameters(),
                    momentum=0.9,
                    lr=self.args["init_lr"],
                    weight_decay=self.args["init_weight_decay"],
                )
            elif self.args["optimizer"] == "adam":
                self.optim = optim.Adam(
                    self._network.parameters(),
                    lr=self.args["init_lr"],
                )
                
        self._init_train(train_loader, test_loader)

    def _init_train(self, train_loader, test_loader):
        prog_bar = tqdm(range(self.args["init_epoch"]))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                output = self._network(inputs)

                logits = output["logits"][:, :self._total_classes]
                f = output['features']
                
                present = targets.unique().to(self._device)
                self.classes_seen = torch.cat((self.classes_seen, present), dim=0).unique()
                
                logits[:, [i for i in range(self._total_classes) if i not in present]] = float('-inf')  # NEW WAY
                
                for x, y in zip(f, targets):
                    with torch.no_grad():
                        if len(x.shape) < 2:
                            x = x.unsqueeze(0)
                        if len(y.shape) == 0:
                            y = y.unsqueeze(0)
                        x_minus_mu = (x - self.muK[y])
                        mult = torch.matmul(x_minus_mu.transpose(1, 0), x_minus_mu)
                        # mult = x_minus_mu @ x_minus_mu
                        delta = mult * self.num_updates / (self.num_updates + 1)
                        self.Sigma = (self.num_updates * self.Sigma + delta) / (self.num_updates + 1)

                        # update class means
                        self.muK[y, :] += (x - self.muK[y, :]) / (self.cK[y] + 1).unsqueeze(0)
                        self.cK[y] += 1
                        self.num_updates += 1
                
                f = self.get_protos(f).to(self._device)
                f_label = f.sum(0).nonzero().flatten()
                f = f.T[f_label]
                # fc recalibration
                
                if len(f) > 0 and self.recab_coef > 0:
                    logits_ori = self._network.fc(f)['logits']
                    logits_ori[:, [i for i in range(self.args['nb_classes']) if i not in f_label.unique().long()]] = float('-inf')
                    loss_recab = F.cross_entropy(logits_ori, f_label.long()).mean()
                
                loss_classif = (F.cross_entropy(logits, targets.long())).mean()
                loss = loss_classif + self.recab_coef * loss_recab
                
                # LR monitoring
                lr = self.optim.param_groups[0]['lr']
                wandb.log({'lr': lr, 'step': self.step})
                
                self.optim.zero_grad()
                loss.backward()

                # gradient reweighting
                for i, (name, param) in enumerate(self._network.named_parameters()):
                    curr_grad = param.grad
                    if curr_grad is not None:
                        if str(i) in self.grad_weight.keys():
                            self.m[str(i)] = self.beta1 * self.m[str(i)] + (1 - self.beta1) * curr_grad
                            self.v[str(i)] = self.beta2 * self.v[str(i)] + (1 - self.beta2) * curr_grad ** 2
                            m_hat = self.m[str(i)] / (1 - self.beta1 ** self.step)
                            v_hat = self.v[str(i)] / (1 - self.beta2 ** self.step)
                            curr_grad = m_hat / (torch.sqrt(v_hat) + 1e-8)
                            
                            self.grad_weight[str(i)] = self.grad_weight[str(i)] + self.args['hypergrad_lr3'] * curr_grad * self.old_grad[str(i)]
                            self.grad_weight[str(i)] = torch.clamp(self.grad_weight[str(i)], 0, self.args['clamp'])

                            param.grad = self.grad_weight[str(i)] * param.grad
                            wandb.log({"grad_w" + str(i): self.grad_weight[str(i)].mean().item(), "step": self.step})
                        else:
                            self.grad_weight[str(i)] = 1.0
                            self.m[str(i)] = 0.0
                            self.v[str(i)] = 0.0
                    self.old_grad[str(i)] = curr_grad
                self.step += 1
                
                self.optim.step()
                losses += loss.item()
                
                if str(loss.item()) == 'nan':
                    print("LOSS IS NAN")
                    sys.exit(0)
                
                wandb.log({
                    'loss': loss.item(),
                    'loss_recab': loss_recab.item(),
                    'step': self.step
                    })    
            
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if self.args['blurry']:
                test_sampler = OnlineTestSampler(self.test_dataset, self.classes_seen)
                test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, sampler=test_sampler, num_workers=num_workers)
                self.test_loader = test_loader

            if epoch % 5 == 0:
                # test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["init_epoch"],
                    losses / len(train_loader),
                    train_acc,
                    0
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args["init_epoch"],
                    losses / len(train_loader),
                    train_acc,
                )

            prog_bar.set_description(info)

        logging.info(info)
    
    def get_protos(self, X):
        X = X.to(self._device)

        with torch.no_grad():
            # initialize parameters for testing
            num_samples = X.shape[0]
            scores = torch.empty((num_samples, self.num_classes))
            mb = min(self.test_batch_size, num_samples)

            # compute/load Lambda matrix
            if self.prev_num_updates != self.num_updates:
                # there have been updates to the model, compute Lambda
                # print('\nFirst predict since model update...computing Lambda matrix...')
                Lambda = torch.pinverse(
                    (1 - self.shrinkage_param) * self.Sigma + self.shrinkage_param * torch.eye(self.input_shape).to(
                        self._device))
                self.Lambda = Lambda
                self.prev_num_updates = self.num_updates
            else:
                Lambda = self.Lambda

            # parameters for predictions
            M = self.muK.transpose(1, 0)
            W = torch.matmul(Lambda, M)
            # c = 0.5 * torch.sum(M * W, dim=0)
            
            return W
    
    # def _eval_cnn(self, loader):
    #     self._network.eval()
    #     y_pred, y_true = [], []
    #     for _, (_, inputs, targets) in enumerate(loader):
    #         inputs = inputs.to(self._device)
    #         with torch.no_grad():
    #             output = self._network(inputs)
    #             f = output["features"]
    #             f = self.pool_feat(f)
    #             outputs = self.predict(f, return_probas=True)
    #         predicts = torch.topk(
    #             outputs, k=self.topk, dim=1, largest=True, sorted=True
    #         )[
    #             1
    #         ]  # [bs, topk]
    #         y_pred.append(predicts.cpu().numpy())
    #         y_true.append(targets.cpu().numpy())

    #     return np.concatenate(y_pred), np.concatenate(y_true)  # [N, topk]
    
    def pool_feat(self, features):
        # feat_size = features.shape[-1]
        # num_channels = features.shape[1]
        # features2 = features.permute(0, 2, 3, 1)  # 1 x feat_size x feat_size x num_channels
        # features3 = torch.reshape(features2, (features.shape[0], feat_size * feat_size, num_channels))
        # feat = features3.mean(1)  # mb x num_channels
        return features
