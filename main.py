import argparse
import os
import h5py
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from torch.utils.data import DataLoader
import torch
from torch import nn
from tensorboardX import SummaryWriter
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import random

from dataset.dataset_ap import (
    RMLgeneralAP as RMLgeneral,
    RMLvalAP as RMLval,
    RMLtestAP as RMLtest,
)

from model.CACESNet import CACESNet
from utils.plot_tSNE import plot_tsne

matplotlib.rcParams['font.family'] = 'sans-serif'


# # 画混淆矩阵
def safe_normalize_confusion(cm: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum = np.maximum(row_sum, eps)
    return cm / row_sum

def plot_confusion_matrix(cm_norm, database, SNR, labels=[]):
    plt.figure(figsize=(10, 10))
    sns.heatmap(
        cm_norm,
        annot=True,
        cmap='Blues',
        fmt='.2f',
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        square=True,
        annot_kws={"fontsize": 20}
    )
    plt.title(database + ' SNR=' + str(SNR) + 'dB')
    plt.xticks(fontsize=20, rotation=45)
    plt.yticks(fontsize=20, rotation=0)
    plt.tight_layout()
    plt.savefig(f'{database}_{SNR}.pdf', bbox_inches='tight', dpi=450)
    plt.close()


# =========================================================
# 训练 epoch
# =========================================================
def train_epoch(num_epoch, data_loader, model, min_SNR, max_SNR, optimizer, criterion, device):
    running_loss = 0.0
    num_total = 0.0
    model.train()

    with tqdm(total=len(data_loader)) as t:
        SNR = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
        SNR_true = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
        y_true = []
        y_pred = []

        for _, (batch_iq, batch_ap, batch_SNR, batch_y) in enumerate(data_loader):
            t.set_description('Epoch %i' % num_epoch)

            batch_size = batch_iq.size(0)
            num_total += batch_size

            batch_iq = batch_iq.to(device, non_blocking=True)  # [B,2,128]
            batch_ap = batch_ap.to(device, non_blocking=True)  # [B,2,128] Amp + dPhase
            batch_y = batch_y.to(device, non_blocking=True)


            if torch.is_tensor(batch_SNR):
                batch_SNR = batch_SNR.detach().cpu().tolist()
            batch_SNR = [int(s) for s in batch_SNR]

            pred_main, pred_iq, pred_ap = model(batch_iq, batch_ap)

            # 3) loss
            loss_main = criterion(pred_main, batch_y)
            loss_iq_aux = criterion(pred_iq, batch_y)
            loss_ap_aux = criterion(pred_ap, batch_y)
            total_loss = loss_main + 0.5 * loss_iq_aux + 0.5 * loss_ap_aux

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            running_loss += float(total_loss.item()) * batch_size

            pred_np = pred_main.detach().argmax(1).cpu().numpy().tolist()
            true_np = batch_y.detach().cpu().numpy().tolist()
            y_true.extend(true_np)
            y_pred.extend(pred_np)

            for i in range(batch_size):
                s = batch_SNR[i]  
                if pred_np[i] == true_np[i]:
                    SNR_true[s] = SNR_true.get(s, 0) + 1
                SNR[s] = SNR.get(s, 0) + 1

            t.set_postfix(loss=running_loss / max(num_total, 1))
            t.update(1)

    running_loss /= max(num_total, 1)

    avg_true, avg_all = 0, 0
    for key in range(min_SNR, max_SNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = (SNR_true[key] / float(SNR[key])) if SNR[key] > 0 else 0.0
    SNR['Avg'] = (avg_true / float(avg_all)) if avg_all > 0 else 0.0

    print(f'Epoch:{num_epoch}, train_loss={running_loss:.6f}, train_acc={SNR["Avg"]:.6f}')
    return running_loss, SNR, y_true, y_pred


# =========================================================
# 验证 epoch
# =========================================================
def val_epoch(num_epoch, data_loader, model, min_SNR, max_SNR, scheduler, criterion, device):
    val_loss = 0.0
    num_total = 0.0
    SNR = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
    SNR_true = dict([(key, 0) for key in range(min_SNR, max_SNR + 1, 2)])
    y_pred = []
    y_true = []
    model.eval()

    with torch.no_grad():
        with tqdm(total=len(data_loader)) as t:
            for _, (batch_iq, batch_ap, batch_SNR, batch_y) in enumerate(data_loader):
                t.set_description('Epoch %i' % num_epoch)

                batch_size = batch_iq.size(0)
                num_total += batch_size

                batch_iq = batch_iq.to(device, non_blocking=True)
                batch_ap = batch_ap.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)

                if torch.is_tensor(batch_SNR):
                    batch_SNR = batch_SNR.detach().cpu().tolist()
                batch_SNR = [int(s) for s in batch_SNR]

                out = model(batch_iq, batch_ap)
                loss = criterion(out, batch_y)

                pred_np = out.detach().argmax(1).cpu().numpy().tolist()
                true_np = batch_y.detach().cpu().numpy().tolist()
                y_true.extend(true_np)
                y_pred.extend(pred_np)

                for i in range(batch_size):
                    s = batch_SNR[i]
                    if pred_np[i] == true_np[i]:
                        SNR_true[s] = SNR_true.get(s, 0) + 1
                    SNR[s] = SNR.get(s, 0) + 1

                val_loss += float(loss.item()) * batch_size
                t.set_postfix(loss=val_loss / max(num_total, 1))
                t.update(1)

    val_loss /= max(num_total, 1)
    scheduler.step(val_loss)

    avg_true, avg_all = 0, 0
    for key in range(min_SNR, max_SNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = (SNR_true[key] / float(SNR[key])) if SNR[key] > 0 else 0.0
    SNR['Avg'] = (avg_true / float(avg_all)) if avg_all > 0 else 0.0

    print(f'Epoch:{num_epoch}, val_loss={val_loss:.6f}, val_acc={SNR["Avg"]:.6f}')
    return val_loss, SNR, y_true, y_pred


# =========================================================
# 测试 epoch
# =========================================================
def test_epoch(num_epoch, data_loader, model, device):
    y_pred = []
    y_true = []
    SNR = []
    model.eval()

    with torch.no_grad():
        for _, (batch_iq, batch_ap, batch_SNR, batch_y) in enumerate(data_loader):
            batch_iq = batch_iq.to(device, non_blocking=True)
            batch_ap = batch_ap.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            out = model(batch_iq, batch_ap)
            y_true.extend(batch_y)
            y_pred.extend(out)

            if torch.is_tensor(batch_SNR):
                batch_SNR = batch_SNR.detach().cpu().tolist()
            batch_SNR = [int(s) for s in batch_SNR]
            SNR.extend(batch_SNR)

    return y_true, y_pred, SNR


# =========================================================
# 主程序
# =========================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser('RML IQ+AP Dual-Domain Model')
    parser.add_argument('--database_path', type=str, default="./dataset")
    parser.add_argument('--database_choose', type=str, default="2016.10b")
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--minSNR', type=int, default=-20) 
    parser.add_argument('--maxSNR', type=int, default=18)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--eval_batch_size', type=int, default=400)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--comment', type=str, default='IQ_AP_DualBranch', help='Comment to describe the saved model')
    parser.add_argument('--drop_path_rate', type=float, default=0.2, help='DropPath rate for ESC blocks')
    args = parser.parse_args()

    # ---- seeds ----
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.makedirs('save_models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    model_tag = f'model_{args.database_choose}_{args.num_epochs}_{args.batch_size}_{args.lr}'
    if args.comment:
        model_tag = model_tag + f'_{args.comment}'

    model_save_path = os.path.join('save_models', model_tag)
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(f'logs/{model_tag}', exist_ok=True)

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print('Device: {}'.format(device))

    # =====================================================
    # 加载数据
    # =====================================================
    if args.database_choose == '2019':
        classes = ['BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', '64PSK',
                   '4QAM', '8QAM', '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
                   '2FSK', '4FSK', '8FSK', '16FSK',
                   '4PAM', '8PAM', '16PAM',
                   'AM-DSB', 'AM-DSB-SC', 'AM-USB', 'AM-LSB', 'FM', 'PM']

        with h5py.File('/root/autodl-fs/HisarMod2019train.h5', 'r') as h5file:
            train = h5file['samples'][:]
            train_label = h5file['labels'][:]
            SNR_tr = h5file['snr'][:]

        snr_idx = np.where((SNR_tr >= args.minSNR) & (SNR_tr <= args.maxSNR))[0]
        train, train_label, SNR_tr = train[snr_idx], train_label[snr_idx], SNR_tr[snr_idx]

        train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(
            train, train_label, SNR_tr,
            test_size=args.test_size, random_state=233,
            stratify=list(zip(train_label, SNR_tr))
        )

        with h5py.File('/root/autodl-fs/HisarMod2019test.h5', 'r') as h5file:
            test = h5file['samples'][:]
            test_label = h5file['labels'][:]
            SNR_te = h5file['snr'][:]

        snr_idx = np.where((SNR_te >= args.minSNR) & (SNR_te <= args.maxSNR))[0]
        test, test_label, SNR_te = test[snr_idx], test_label[snr_idx], SNR_te[snr_idx]

        train_dataset = RMLgeneral(train, train_label, SNR_tr)
        val_dataset = RMLval(val, val_label, SNR_va)
        test_dataset = RMLtest(test, test_label, SNR_te)

    else:
            data = pd.read_pickle(os.path.join(args.database_path, 'RML2016.10b.dat'))
            classes = ['8PSK', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'AM-DSB', 'WBFM']

        train_buffer, val_buffer, test_buffer = [[], [], []], [[], [], []], [[], [], []]
        for item in data.items():
            (label, SNR), samples = item
            if SNR < args.minSNR or SNR > args.maxSNR or label not in classes:
                continue

            labels = np.full(len(samples), classes.index(label))
            SNR_arr = np.full(len(samples), SNR)

            X, x, Y, y, SNR_tr, SNR_te = train_test_split(
                samples, labels, SNR_arr,
                test_size=args.test_size, random_state=233,
                stratify=labels
            )

            train, val, train_label, val_label, SNR_tr, SNR_va = train_test_split(
                X, Y, SNR_tr,
                test_size=0.25, random_state=233,
                stratify=Y
            )

            train_buffer[0].extend(train); train_buffer[1].extend(train_label); train_buffer[2].extend(SNR_tr)
            val_buffer[0].extend(val); val_buffer[1].extend(val_label); val_buffer[2].extend(SNR_va)
            test_buffer[0].extend(x); test_buffer[1].extend(y); test_buffer[2].extend(SNR_te)

        train_dataset = RMLgeneral(np.array(train_buffer[0]), np.array(train_buffer[1]), np.array(train_buffer[2]))
        val_dataset = RMLval(np.array(val_buffer[0]), np.array(val_buffer[1]), np.array(val_buffer[2]))
        test_dataset = RMLtest(np.array(test_buffer[0]), np.array(test_buffer[1]), np.array(test_buffer[2]))

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=4,
        pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.eval_batch_size,
        shuffle=False, num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.eval_batch_size,
        shuffle=False, num_workers=4,
        pin_memory=True
    )

    num_classes = len(classes)

    # =====================================================
    base_len = 1024 if args.database_choose == "2019" else 128

    model = CACESNet(
        num_classes=num_classes,
        embed_dim=64,
        depth=6,
        drop_path_rate=args.drop_path_rate,
        base_len=base_len,
    ).to(device)

    print(f'{sum(p.numel() for p in model.parameters()):,} total parameters.')

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3, verbose=True, min_lr=5e-5)

    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print('Model loaded : {}'.format(args.model_path))

    # =====================================================
    # 训练 + 早停 + 日志
    # =====================================================
    epochs_without_improvement, patience, max_acc = 0, 10, 0.0
    writer = SummaryWriter('logs/{}'.format(model_tag))

    for epoch in range(args.num_epochs):
        train_loss, train_ACC, train_true, train_pred = train_epoch(
            epoch, train_loader, model,
            args.minSNR, args.maxSNR,
            optimizer, criterion, device
        )
        writer.add_scalar('train_loss', train_loss, epoch)

        val_loss, val_ACC, val_true, val_pred = val_epoch(
            epoch, val_loader, model,
            args.minSNR, args.maxSNR,
            scheduler, criterion, device
        )
        writer.add_scalar('val_loss', val_loss, epoch)

        if val_ACC['Avg'] > max_acc:
            torch.save(model.state_dict(), os.path.join(model_save_path, 'weight.pt'))
            print(f"max_acc:{max_acc:.6f} ====> {val_ACC['Avg']:.6f}")
            max_acc, epochs_without_improvement = val_ACC['Avg'], 0
        else:
            epochs_without_improvement += 1
            print(f'epochs_without_improvement:{epochs_without_improvement}/{patience}')

        tracc = pd.DataFrame.from_dict(train_ACC, orient='index', columns=['0']).reset_index(names='SNR')
        vaacc = pd.DataFrame.from_dict(val_ACC, orient='index', columns=['0']).reset_index(names='SNR')
        if epoch == 0:
            tracc.to_csv(f'logs/{model_tag}/Train_Epoch.csv', index=False)
            vaacc.to_csv(f'logs/{model_tag}/Val_Epoch.csv', index=False)
        else:
            tr = pd.read_csv(f'logs/{model_tag}/Train_Epoch.csv'); tr.insert(tr.shape[1], f'{epoch}', tracc['0'])
            va = pd.read_csv(f'logs/{model_tag}/Val_Epoch.csv'); va.insert(va.shape[1], f'{epoch}', vaacc['0'])
            tr.to_csv(f'logs/{model_tag}/Train_Epoch.csv', index=False)
            va.to_csv(f'logs/{model_tag}/Val_Epoch.csv', index=False)

        train_cm = confusion_matrix(train_true, train_pred, labels=list(range(num_classes)))
        val_cm = confusion_matrix(val_true, val_pred, labels=list(range(num_classes)))
        plot_confusion_matrix(np.around(safe_normalize_confusion(train_cm), 2), args.database_choose, 'all_train', labels=classes)
        plot_confusion_matrix(np.around(safe_normalize_confusion(val_cm), 2), args.database_choose, 'all_val', labels=classes)

        if epochs_without_improvement >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

    # =====================================================
    # 测试
    # =====================================================
    model.load_state_dict(torch.load(os.path.join(model_save_path, 'weight.pt'), map_location=device))
    start = time.time()
    test_true, test_pred, test_SNR = test_epoch(0, test_loader, model, device)
    print('Avg_test_time:', (time.time() - start) / max(len(test_pred), 1))

    pred = torch.stack(test_pred).cpu().data.numpy().argmax(1).tolist()
    true = torch.stack(test_true).cpu().data.numpy().tolist()

    test_SNR = [int(s) for s in test_SNR]

    SNR = dict([(k, 0) for k in range(args.minSNR, args.maxSNR + 1, 2)])
    SNR_true = dict([(k, 0) for k in range(args.minSNR, args.maxSNR + 1, 2)])
    for i in range(len(pred)):
        if pred[i] == true[i]:
            SNR_true[test_SNR[i]] += 1
        SNR[test_SNR[i]] += 1

    avg_true, avg_all = 0, 0
    for key in range(args.minSNR, args.maxSNR + 1, 2):
        avg_all += SNR[key]
        avg_true += SNR_true[key]
        SNR[key] = (SNR_true[key] / float(SNR[key])) if SNR[key] > 0 else 0.0
    SNR['Avg'] = (avg_true / float(avg_all)) if avg_all > 0 else 0.0
    print(f"test_acc={SNR['Avg']:.6f}")

    pd.DataFrame.from_dict(SNR, orient='index', columns=['0']).reset_index(names='SNR').to_csv(
        f'logs/{model_tag}/Test_ACC.csv', index=False
    )

    mod_dic = {}
    for snr in range(args.minSNR, args.maxSNR + 1, 2):
        SNR_cm = [i for i in zip(test_SNR, pred, true) if i[0] == snr]
        if len(SNR_cm) == 0:
            continue
        t_cm, p_cm = [i[2] for i in SNR_cm], [i[1] for i in SNR_cm]

        t_cls, a_cls = np.zeros(num_classes), np.zeros(num_classes)
        for p, gt in zip(p_cm, t_cm):
            if p == gt:
                t_cls[p] += 1
            a_cls[gt] += 1
        mod_dic[snr] = [(t_cls[i] / a_cls[i] if a_cls[i] > 0 else 0.0) for i in range(num_classes)]
        pd.DataFrame.from_dict(mod_dic, orient='index', columns=classes).reset_index(names='SNR').to_csv(
            f'logs/{model_tag}/Test_mod_SNR.csv', index=False
        )

        cm = confusion_matrix(t_cm, p_cm, labels=list(range(num_classes)))
        plot_confusion_matrix(np.around(safe_normalize_confusion(cm), 2), args.database_choose, snr, labels=classes)

        SNR_tsne_ = [i for i in zip(test_SNR,
                                    torch.stack(test_pred).cpu().data.numpy(),
                                    torch.stack(test_true).cpu().data.numpy()) if i[0] == snr]
        if len(SNR_tsne_) > 0:
            _, p_0, t_0 = zip(*SNR_tsne_)
            plot_tsne(np.array(list(p_0)), np.array(list(t_0)), args.database_choose, snr, classes)
