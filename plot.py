import numpy as np
import csv
from tensorflow import set_random_seed
seed = 2
np.random.seed(seed)
set_random_seed(seed)

import keras
import tempfile
import keras.models
import scipy.stats as stats
from keras import backend as K
from shift_detector import *
from shift_locator import *
from shift_applicator import *
from data_utils import *
from shared_utils import *
import os
import sys
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc
import softmaxRegressionTrain as SRT
rc('font',**{'family':'serif','serif':['Times']})
rc('text', usetex=True)
rc('axes', labelsize=22)
rc('xtick', labelsize=22)
rc('ytick', labelsize=22)
rc('legend', fontsize=13)

mpl.rcParams['text.latex.preamble'] = [r'\usepackage{amsmath}']

plt.rcParams['figure.figsize'] = (8, 4)
linestyles = [ '-.', '--', ':','-.', '--', ':','-.', '--',':', '-.','--', '-','-','-','-']
brightness = [1.25, 1.0, 0.75, 0.5]
format = ['-o', '-h', '-p', '-s', '-D', '-v','-*','-d','-^','-H', '-P','-+', '-<', '->', '-X']
markers = ['o', 'h', 'p', 's', 'D', 'v','*', 'd','^', 'H', 'P','+', '<', '>', 'X']
colors_old = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
              '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
              '#bcbd22', '#17becf']
colors = ['#e2a0bc', '#bce2a0', '#f5ec8e', '#9c91de', '#625b57',
          '#76B7B2', '#0abb3b', '#6655cc', '#add8e6', '#e6add8',
          '#ee9f2e','#3eb0f7' ,'#f44336','#f856e3','#B22222']
datset = sys.argv[1]
test_type = sys.argv[3]
path = './paper_results/'
path += test_type + '/'
path += datset + '_'
path += sys.argv[2] + '/'

path1 = './paper_results/'
path1 += test_type + '/'
path1 += 'results_selection' + '/'
path1 += 'results_selection' + '/'
path1 += datset + '_'
path1 += sys.argv[2] + '/'

if not os.path.exists(path):
    os.makedirs(path)

# Define shift types.
if sys.argv[2] == 'large_gn_shift':
    shifts = [
         'large_gn_shift_0',
        'large_gn_shift_0.01',
        'large_gn_shift_0.05',
        'large_gn_shift_0.1'
    ]
# shifts = ['large_gn_shift_0']
elif sys.argv[2] == 'adversarial_shift':
    shifts = [
        'adversarial_shift_0',
        'adversarial_shift_0.01',
        'adversarial_shift_0.05',
        'adversarial_shift_0.1'
    ]
    # shifts = ['adversarial_shift_0']
elif sys.argv[2] == 'ko_shift':
    shifts = ['ko_shift_0.1',
              'ko_shift_0.5',
              'ko_shift_1.0']
elif sys.argv[2] == 'large_image_shift':
    shifts = [
        'large_img_shift_0',
        'large_img_shift_0.01',
        'large_img_shift_0.05',
        'large_img_shift_0.1'
    ]
    # shifts = ['large_img_shift_0']
elif sys.argv[2] == 'medium_img_shift+ko_shift':
    shifts = ['medium_img_shift_0.5+ko_shift_0.1',
              'medium_img_shift_0.5+ko_shift_0.5',
              'medium_img_shift_0.5+ko_shift_1.0']
    if test_type == 'univ':
        samples = [10, 20, 50, 100, 200, 500, 1000, 9000]
elif sys.argv[2] == 'only_zero_shift+medium_img_shift':
    shifts = ['only_zero_shift+medium_img_shift_0.1',
              'only_zero_shift+medium_img_shift_0.5',
              'only_zero_shift+medium_img_shift_1.0']
    samples = [10, 20, 50, 100, 200, 500, 1000]
else:
    shifts = []

if datset == 'coil100' and test_type == 'univ':
    samples = [10, 20, 50, 100, 200, 500, 1000, 2400]

if datset == 'mnist_usps':
    samples = [10, 20, 50, 100, 200, 500, 1000]

sign_level = 0.05

md_tests = [
    MultidimensionalTest.MMD.value,MultidimensionalTest.FR.value,MultidimensionalTest.Energy.value,
    MultidimensionalTest.C2ST_NN.value,MultidimensionalTest.AutoML.value,
    MultidimensionalTest.LSDD.value,MultidimensionalTest.D3.value,MultidimensionalTest.KNN.value,
    MultidimensionalTest.SmoothKNN.value,MultidimensionalTest.KFN.value,MultidimensionalTest.halfKFN.value,
    MultidimensionalTest.KFN_ours_5.value, MultidimensionalTest.KFN_ours_10.value,
    MultidimensionalTest.KFN_ours_20.value]

md_tests_time = [
    MultidimensionalTest.halfKFN.value,
    MultidimensionalTest.KFN_ours_5.value, MultidimensionalTest.KFN_ours_10.value,
    MultidimensionalTest.KFN_ours_20.value]

# samples = [10, 20, 50, 100, 200, 500, 1000]
samples = [100, 200, 500, 1000]
# samples = [1000]
re = 20
k=1
for shift_idx, shift in enumerate(shifts):
    shift_path = path + shift +'_M'+ str(re)+'k'+ str(k) + '/'
    sum_power = []
    with open('%s/mean_power_vals.csv' % shift_path, 'r') as file:
        # 创建 CSV 读取器
        csv_reader = csv.reader(file)
        # print(csv_reader)
        # 逐行读取数据
        for row in csv_reader:
            # 每一行数据都作为一个列表
            row = [float(x) for x in row]
            sum_power.append(row)
        sum_power = np.array(sum_power)
        print(sum_power)

    for dr_idx, dr in enumerate(md_tests):
        print(sum_power[:, 1])
        plt.plot(np.array(samples), sum_power[:, dr_idx], format[dr], color=colors[dr], marker=markers[dr],
                 linestyle=linestyles[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    plt.axhline(y=sign_level, color='k')
    plt.xlabel('Sample size of dataset from $p$')
    if shift_idx == 0:
        plt.ylabel('Type I Error')
    else:
        plt.ylabel('power')
    plt.xticks(ticks=np.array(samples))
    plt.yticks(ticks=np.linspace(0, 1, 11))
    plt.savefig("%s/%s_%s_multivre.png" % (shift_path,datset,shift), bbox_inches='tight')
    plt.legend(loc=2, prop={'size': 16}, ncol=2)
    plt.savefig("%s/%s_%s_multivre_legend.png" % (shift_path,datset,shift), bbox_inches='tight')
    plt.clf()

    for si, sample in enumerate(samples):
        for i, i_name in enumerate([5,10,20]):
            csv_name = f"{test_type}_{datset}_{si}_{i}_mean_T.csv"
            csv_full_path = os.path.join(shift_path, csv_name)

            if os.path.exists(csv_full_path):
                # 从文件加载 Bootstrap 统计量均值数据
                data_to_plot = np.loadtxt(csv_full_path, delimiter=",")

                # 如果数据是多维的，根据您的注释取最后一列 (对应 M 次 Bootstrap 的结果)
                if data_to_plot.ndim > 1:
                    data_to_plot = data_to_plot.flatten()

                plt.figure(figsize=(6, 6))

                # 绘制 Q-Q 图：检验是否符合 Theorem 3.2 描述的正态分布
                # 根据论文，Bootstrap 均值应趋于 N(μ, σ²/M)
                res = stats.probplot(data_to_plot, dist="norm", plot=plt)

                # 自定义样式使其符合论文插图风格
                line = plt.gca().get_lines()[1]
                line.set_color('red')  # 理论参考线设为红色
                line.set_linewidth(2)
                dots = plt.gca().get_lines()[0]
                dots.set_markerfacecolor('none')  # 样本点设为空心
                dots.set_markeredgecolor('blue')
                dots.set_alpha(0.6)

                plt.title(" ", fontsize=14)
                plt.xlabel("Theoretical Quantiles", fontsize=16)
                plt.ylabel("Ordered Bootstrap Mean Statistics", fontsize=16)

                # 打印拟合优度 R^2 以便在控制台确认
                print(f"Shift: {shift}, Sample: {sample}, R^2: {res[1][2] ** 2:.4f}")

                plt.grid(True, linestyle=':', alpha=0.6)
                save_name = f"QQ_halfkfn_bootstrap_{test_type}_{datset}_{sample}_{i_name}.png"
                plt.savefig(os.path.join(shift_path, save_name), bbox_inches='tight')
                plt.close()  # 释放内存

    shift_path_time = path1 + shift + '_M' + str(re) + 'k' + str(k) + '/'
    all_runs_time = []

    # # 1. 读取 100 轮数据
    # for i in range(100):
    #     file_p = os.path.join(shift_path_time, str(i), 'dr_method_time.csv')
    #     if not os.path.exists(file_p):
    #         continue
    #     try:
    #         data = np.loadtxt(file_p, delimiter=",")
    #         # 确保 data 形状是 (len(samples), len(md_tests))
    #         if data.shape == (len(samples), len(md_tests)):
    #             all_runs_time.append(data)
    #     except Exception as e:
    #         print(f"读取 run {i} 失败: {e}")
    #
    # # 2. 计算均值 (轴 0 是 100 轮次数)
    # if len(all_runs_time) > 0:
    #     all_runs_time_arr = np.array(all_runs_time)  # 形状: (runs, samples, methods)
    #     mean_time = np.mean(all_runs_time_arr, axis=0)  # 形状: (samples, methods)
    #     print(f"均值计算成功，形状: {mean_time.shape}")
    # else:
    #     print("未找到任何时间数据文件！")
    #     continue
    #
    # # 3. 开始绘图 (画布放在循环外，保证画在一起)
    # plt.figure(figsize=(10, 7))
    #
    # # 建立一个映射：md_test 的枚举值 -> 它在 mean_time 里的列索引
    # # 因为 mean_time 的列是严格按照 md_tests 列表的顺序生成的
    # test_to_col_idx = {val: idx for idx, val in enumerate(md_tests)}
    #
    # for dr in md_tests_time:
    #     if dr in test_to_col_idx:
    #         col_idx = test_to_col_idx[dr]  # 找到该方法对应的列
    #
    #         # 获取该方法在不同 sample 下的平均时间
    #         y_values = mean_time[:, col_idx]
    #
    #         # 绘图
    #         plt.plot(np.array(samples), y_values,
    #                  format[dr],  # 使用该方法对应的格式
    #                  color=colors[dr],
    #                  marker=markers[dr],
    #                  linestyle=linestyles[dr],
    #                  label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    #     else:
    #         print(f"警告: 方法 {dr} 不在 md_tests 列表中，无法绘图")
    #
    # # 4. 图表装饰
    # plt.axhline(y=sign_level, color='k', linestyle=':', alpha=0.3)  # 仅作参考
    # plt.xlabel('Sample size of dataset from $p$', fontsize=20)
    # plt.ylabel('Average CPU Time (s)', fontsize=20)
    # plt.xticks(ticks=np.array(samples))
    #
    # # 动态调整 Y 轴刻度，避免 0-10 太大的问题
    # max_time = np.max(mean_time[:, [test_to_col_idx[d] for d in md_tests_time if d in test_to_col_idx]])
    # plt.ylim(0, max_time * 1.2)  # 留出 20% 的上方空间
    #
    # plt.grid(True, which='both', linestyle='--', alpha=0.5)
    # plt.legend(loc='best', prop={'size': 18}, ncol=1)
    #
    # # 保存图片
    # plt.savefig("%s/time_sample_comp_combined.png" % shift_path_time, bbox_inches='tight')
    # print(f"图表已保存至: {shift_path_time}")
# (X_tr_orig, y_tr_orig), (X_val_orig, y_val_orig), (X_te_orig, y_te_orig), orig_dims, nb_classes = \
#             import_dataset(datset, shuffle=True)
#
# X_tr_orig = normalize_datapoints(X_tr_orig, 255.)
# X_te_orig = normalize_datapoints(X_te_orig, 255.)
# X_val_orig = normalize_datapoints(X_val_orig, 255.)
# print(X_tr_orig.shape,X_te_orig.shape,X_val_orig.shape)
