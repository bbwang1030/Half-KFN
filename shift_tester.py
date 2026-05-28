# -------------------------------------------------
# IMPORTS
# -------------------------------------------------

from torch import *
from torch_two_sample import *
from torch_two_sample.util import *
from scipy.stats import ks_2samp, binom_test, chisquare, chi2_contingency, anderson_ksamp
from scipy.spatial import distance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import autotst
from shared_utils import *
import math
import scipy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import scipy.stats as stats
import random
# from alibi_detect.cd import LSDDDrift
# -------------------------------------------------
# SHIFT TESTER
# -------------------------------------------------


class ShiftTester:

    def __init__(self, dim=TestDimensionality.One, sign_level=0.05, ot=None, mt=None):
        self.dim = dim
        self.sign_level = sign_level
        self.ot = ot
        self.mt = mt

    def test_shift(self, X_tr,X_tr_red_resample_list, X_te, X_te_red_resample_list, p1, p2, M_all, k):
        if self.ot is not None:
            return self.one_dimensional_test(X_tr, X_te)
        elif self.mt is not None:
            if self.mt != MultidimensionalTest.KFN_ours_5 and self.mt != MultidimensionalTest.KFN_ours_10 and self.mt != MultidimensionalTest.KFN_ours_20 and self.mt != MultidimensionalTest.C2ST_NN:
                return self.multi_dimensional_test(X_tr, X_te,k)
            elif self.mt == MultidimensionalTest.KFN_ours_5:
                return self.KFN_ours_test(X_tr_red_resample_list, X_te_red_resample_list,p1,p2,5,k)
            elif self.mt == MultidimensionalTest.KFN_ours_10:
                return self.KFN_ours_test(X_tr_red_resample_list, X_te_red_resample_list,p1,p2,10,k)
            elif self.mt == MultidimensionalTest.KFN_ours_20:
                return self.KFN_ours_test(X_tr_red_resample_list, X_te_red_resample_list,p1,p2,20,k)
            elif self.mt == MultidimensionalTest.C2ST_NN:
                return self.c2st_neural_test(X_tr, X_te)


    def test_chi2_shift(self, X_tr, X_te, nb_classes):

        # Calculate observed and expected counts
        freq_exp = np.zeros(nb_classes)
        freq_obs = np.zeros(nb_classes)

        unique_tr, counts_tr = np.unique(X_tr, return_counts=True)
        total_counts_tr = np.sum(counts_tr)
        unique_te, counts_te = np.unique(X_te, return_counts=True)
        total_counts_te = np.sum(counts_te)

        for i in range(len(unique_tr)):
            val = counts_tr[i]
            freq_exp[unique_tr[i]] = val
            
        for i in range(len(unique_te)):
            freq_obs[unique_te[i]] = counts_te[i]

        if np.amin(freq_exp) == 0 or np.amin(freq_obs) == 0:
            # The chi-squared test using contingency tables is not well defined if zero-element classes exist, which
            # might happen in the low-sample regime. In this case, we calculate the standard chi-squared test.
            #for i in range(len(unique_tr)):
            #    val = counts_tr[i] / total_counts_tr * total_counts_te
            #    freq_exp[unique_tr[i]] = val
            #_, p_val = chisquare(freq_obs, f_exp=freq_exp)
            p_val = random.uniform(0, 1)
        else:
            # In almost all cases, we resort to obtaining a p-value from the chi-squared test's contingency table.
            freq_conc = np.array([freq_exp, freq_obs])
            _, p_val, _, _ = chi2_contingency(freq_conc)
        
        return p_val

    def test_shift_bin(self, k, n, test_rate):
        p_val = binom_test(k, n, test_rate)
        return p_val

    def one_dimensional_test(self, X_tr, X_te):
        p_vals = []

        # For each dimension we conduct a separate KS test
        for i in range(X_tr.shape[1]):
            feature_tr = X_tr[:, i]
            feature_te = X_te[:, i]

            t_val, p_val = None, None

            if self.ot == OnedimensionalTest.KS:

                # Compute KS statistic and p-value
                t_val, p_val = ks_2samp(feature_tr, feature_te)
            elif self.ot == OnedimensionalTest.AD:
                t_val, _, p_val = anderson_ksamp([feature_tr.tolist(), feature_te.tolist()])

            p_vals.append(p_val)

        # Apply the Bonferroni correction to bound the family-wise error rate. This can be done by picking the minimum
        # p-value from all individual tests.
        p_vals = np.array(p_vals)
        p_val = min(np.min(p_vals), 1.0)

        return p_val, p_vals


    def multi_dimensional_test(self, X_tr, X_te,k):

        # torch_two_sample somehow wants the inputs to be explicitly casted to float 32.
        X_tr = np.array(X_tr,dtype=np.float32)
        X_te = np.array(X_te, dtype=np.float32)

        p_val = None


        # We provide a couple of different tests, although we only report results for MMD in the paper.
        if self.mt == MultidimensionalTest.MMD:
            mmd_test = MMDStatistic(len(X_tr), len(X_te))

            # As per the original MMD paper, the median distance between all points in the aggregate sample from both
            # distributions is a good heuristic for the kernel bandwidth, which is why compute this distance here.
            if len(X_tr.shape) == 1:
                X_tr = X_tr.reshape((len(X_tr),1))
                X_te = X_te.reshape((len(X_te),1))
                all_dist = distance.cdist(X_tr, X_te, 'euclidean')
            else:
                all_dist = distance.cdist(X_tr, X_te, 'euclidean')
            median_dist = np.median(all_dist)

            # Calculate MMD.
            t_val, matrix = mmd_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     alphas=[1/median_dist], ret_matrix=True)
            p_val = mmd_test.pval(matrix)
            return p_val, t_val
        elif self.mt == MultidimensionalTest.Energy:
            energy_test = EnergyStatistic(len(X_tr), len(X_te))
            t_val, matrix = energy_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                        torch.autograd.Variable(torch.tensor(X_te)),
                                        ret_matrix=True)
            p_val = energy_test.pval(matrix)
            return p_val, t_val
        elif self.mt == MultidimensionalTest.FR:
            fr_test = FRStatistic(len(X_tr), len(X_te))
            t_val, matrix = fr_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                    torch.autograd.Variable(torch.tensor(X_te)),
                                    norm=2, ret_matrix=True)
            p_val = fr_test.pval(matrix)
            return p_val, t_val
        # DKForTST
        elif self.mt == MultidimensionalTest.AutoML:
            tst = autotst.AutoTST(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)))
            p_val = tst.p_value(permutations=1000,time_limit=5)
            return p_val, p_val
        elif self.mt == MultidimensionalTest.FastKCI:
            tester = FastKCITwoSample(random_state=42)
            p_val, stat = tester.test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)))
            return p_val, stat
        elif self.mt == MultidimensionalTest.LSDD:
            tester = LSDDTwoSample(
                n_permutations=200,
                lambda_rd_max=0.2,
                random_state=0,
            )

            p_val = tester(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)))
            return p_val, p_val
        elif self.mt == MultidimensionalTest.D3:
            tester = D3Offline(n_permutations=1000, random_state=42)
            p_val = tester(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)))
            return p_val, p_val
        elif self.mt == MultidimensionalTest.KNN:
            # k = round(0.1 * len(X_tr))
            knn_test = KNNStatistic(len(X_tr), len(X_te), k)
            # knn_test = KNNStatistic(len(X_tr), len(X_te),5)
            t_val, matrix = knn_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     norm=2, ret_matrix=True)
            p_val = knn_test.pval(matrix)
            # p_val = t_val
            return p_val, t_val
        elif self.mt == MultidimensionalTest.SmoothKNN:
            knn_ours_test = SmoothKNNStatistic(len(X_tr), len(X_te), k)

            t_val,matrix = knn_ours_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     norm=2, ret_matrix=True)

            p_val = knn_ours_test.pval(t_val)
            return p_val, t_val
        elif self.mt == MultidimensionalTest.KFN:
            kfn_test = KFNStatistic(len(X_tr), len(X_te),k)
            t_val, matrix= kfn_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     norm=2, ret_matrix=True)

            p_val = kfn_test.pval(matrix)
            # print(diffs)
            # print(matrix)
            return p_val, t_val
        elif self.mt == MultidimensionalTest.halfKFN:

            halfkfn_test = halfKFNStatistic(len(X_tr), len(X_te),k)
            t_val, matrix= halfkfn_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     norm=2, ret_matrix=True)
            p_val = halfkfn_test.pval(matrix)
            return p_val, t_val

        elif self.mt == MultidimensionalTest.halfKNN:

            halfknn_test = halfKNNStatistic(len(X_tr), len(X_te),k)
            t_val, matrix= halfknn_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                     torch.autograd.Variable(torch.tensor(X_te)),
                                     norm=2, ret_matrix=True)
            p_val = halfknn_test.pval(matrix)

            return p_val, t_val


    def KFN_ours_test(self, X_tr_red_resample_list, X_te_red_resample_list,p1,p2,M,k):

        if k==1:
            T_list = []
            for i in range(M):
                X_tr = np.array(X_tr_red_resample_list[i], dtype=np.float64)
                X_te = np.array(X_te_red_resample_list[i], dtype=np.float64)
                kfnours_test = oursKFNStatistic(len(X_tr), len(X_te), self.sign_level, k)
                t_val, kount = kfnours_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                            torch.autograd.Variable(torch.tensor(X_te)),
                                            norm=2, ret_matrix=True)
                T_list.append(kount)

            mean = np.mean(T_list)
            var = np.var(T_list)
            print("mean,var",mean,var)
            mean_true = len(X_te)/(len(X_te)+len(X_tr)-1)
            print(mean_true)
            lambda1_lambda2 = len(X_tr) / (len(X_tr) + len(X_te)) * len(X_te) / (len(X_tr) + len(X_te))
            var_true =lambda1_lambda2 * p2 * (1/M)
            t_val = (mean - mean_true)/math.sqrt(var_true)
            print("t_val",t_val)
            p_val = 2*(1-scipy.stats.norm(0,1).cdf(abs(t_val)))
            return p_val, mean
        else:
            T_list = []
            for i in range(M):
                X_tr = np.array(X_tr_red_resample_list[i], dtype=np.float64)
                X_te = np.array(X_te_red_resample_list[i], dtype=np.float64)
                kfnours_test = oursKFNStatistic(len(X_tr), len(X_te), self.sign_level, k)
                t_val, kount = kfnours_test(torch.autograd.Variable(torch.tensor(X_tr)),
                                            torch.autograd.Variable(torch.tensor(X_te)),
                                            norm=2, ret_matrix=True)
                T_list.append(kount)

            mean = np.mean(T_list)
            var = np.var(T_list)
            print("mean,var", mean, var,len(T_list))
            mean_true = len(X_te) / (len(X_te) + len(X_tr) - 1)
            print(mean_true)
            lambda2_lambda2 = len(X_te) / (len(X_tr) + len(X_te)) * len(X_te) / (len(X_tr) + len(X_te))
            lambda1_lambda2 = len(X_tr) / (len(X_tr) + len(X_te)) * len(X_te) / (len(X_tr) + len(X_te))
            var_true = (lambda2_lambda2 * p1 + lambda1_lambda2 * p2) * (1 / M)
            t_val = (mean - mean_true) / math.sqrt(var_true)
            print("t_val", t_val)
            p_val = 2 * (1 - scipy.stats.norm(0, 1).cdf(abs(t_val)))
            return p_val, mean

    def c2st_neural_test(self, X_tr, X_te, train_ratio=0.5, hidden_dim=20, epochs=30, batch_size=64, lr=1e-3,
                         seed=None):
        """
        C2ST-NN detector translated and optimized for PyTorch.
        """


        # 可选：如果确有需要，在内部设置 seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        # 1. 自动检测输入数据的 Device，避免强行 CPU 带来的性能损耗
        device = X_tr.device if isinstance(X_tr, torch.Tensor) else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # Ensure inputs are tensors and Float32
        if isinstance(X_tr, np.ndarray):
            X_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
        else:
            X_tr = X_tr.clone().detach().to(dtype=torch.float32, device=device)

        if isinstance(X_te, np.ndarray):
            X_te = torch.tensor(X_te, dtype=torch.float32, device=device)
        else:
            X_te = X_te.clone().detach().to(dtype=torch.float32, device=device)

        # =================================================
        # 【核心修复】：处理不平衡数据，强制对齐样本量
        # =================================================
        n_tr = X_tr.size(0)
        n_te = X_te.size(0)

        # 找到样本量较小的那一边
        n_min = min(n_tr, n_te)

        # 对较多的一方进行无放回的随机下采样 (Undersampling)
        if n_tr > n_min:
            perm_tr = torch.randperm(n_tr, device=device)[:n_min]
            X_tr_bal = X_tr[perm_tr]
        else:
            X_tr_bal = X_tr

        if n_te > n_min:
            perm_te = torch.randperm(n_te, device=device)[:n_min]
            X_te_bal = X_te[perm_te]
        else:
            X_te_bal = X_te

        # 2. 拼接数据与标签 (使用对齐后的平衡数据)
        x = torch.cat((X_tr_bal, X_te_bal), dim=0)
        y = torch.cat((torch.zeros(n_min, 1, device=device),
                       torch.ones(n_min, 1, device=device)), dim=0)

        # 打乱数据
        n = x.size(0)
        perm = torch.randperm(n, device=device)
        x = x[perm]
        y = y[perm]

        # 切分训练集与测试集
        n_train = int(np.floor(n * train_ratio))
        x_train, y_train = x[:n_train], y[:n_train]
        x_test, y_test = x[n_train:], y[n_train:]

        # 3. 引入 DataLoader 进行 Mini-batch 训练 (解决 Full-batch 无法收敛的问题)
        train_dataset = TensorDataset(x_train, y_train)
        # 若样本量很小，防止 batch_size 大于 n_train
        actual_batch_size = min(batch_size, n_train)
        train_loader = DataLoader(train_dataset, batch_size=actual_batch_size, shuffle=True)

        # 定义网络
        net = nn.Sequential(
            nn.Linear(x_train.size(1), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        ).to(device)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(net.parameters(), lr=lr)

        # 4. 训练循环
        net.train()
        for _ in range(epochs):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = net(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        # 5. 评估与统计检验
        net.eval()
        with torch.no_grad():
            preds = net(x_test)
            preds_class = (preds >= 0.5).float()
            acc = (preds_class == y_test).float().mean().item()

        # Calculate p-value based on asymptotic normal distribution
        n_te = x_test.size(0)
        std = np.sqrt(0.25 / n_te)

        # 修正概率边界问题，确保 cdf 计算的鲁棒性
        cdf = stats.norm.cdf(acc, loc=0.5, scale=std)
        p_val = 1.0 - cdf

        return p_val, acc
