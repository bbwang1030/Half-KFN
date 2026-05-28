# -------------------------------------------------
# IMPORTS
# -------------------------------------------------
import os
import warnings

# 1) 屏蔽 TensorFlow C++ 后端日志
# 0 = all logs
# 1 = filter INFO
# 2 = filter INFO and WARNING
# 3 = filter INFO, WARNING, and ERROR
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# 2) 屏蔽 Python warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore")

# 3) 屏蔽 TensorFlow Python logger
import tensorflow as tf
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
try:
    tf.get_logger().setLevel("ERROR")
except Exception:
    pass

import torch
from collections import Counter
import numpy as np
from tensorflow import set_random_seed
seed = 42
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
import sys
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import rc
import softmaxRegressionTrain as SRT
# -------------------------------------------------
# PLOTTING HELPERS
# -------------------------------------------------


rc('font',**{'family':'serif','serif':['Times']})
rc('text', usetex=True)
rc('axes', labelsize=22)
rc('xtick', labelsize=22)
rc('ytick', labelsize=22)
rc('legend', fontsize=13)

mpl.rcParams['text.latex.preamble'] = [r'\usepackage{amsmath}']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 终极修正版：基于 X 的伪标签进行类内分层重采样 ---
def class_sample_sizes(X, target_sample_size):
    preds = np.argmax(X, axis=1)
    classes, counts = np.unique(preds, return_counts=True)
    proportions = counts / len(preds)
    class_sample_sizes = np.round(proportions * target_sample_size).astype(int)

    # 3. 修正四舍五入造成的微小误差，确保总数绝对等于 target_sample_size
    diff = target_sample_size - class_sample_sizes.sum()
    if diff != 0:
        class_sample_sizes[np.argmax(class_sample_sizes)] += diff

    return preds, classes,class_sample_sizes


    # return X[sampled_indices], y[sampled_indices]

def count_pairs_excluding_diag(v_r, v_s):
    """
    v_r, v_s: torch Tensor, shape (n,), dtype long/int64/int32 都行
    返回: 有序对计数 # {(i,j), i!=j: v_r[i] == v_s[j]}
    """
    # 拉到 CPU，转成 Python int 列表（老 torch 最稳）
    vr = v_r.detach().cpu().tolist()
    vs = v_s.detach().cpu().tolist()

    cr = Counter(vr)  # c_r(t)
    cs = Counter(vs)  # c_s(t)

    # sum_t c_r(t)*c_s(t)
    prod_sum = 0
    for t, c in cr.items():
        prod_sum += c * cs.get(t, 0)

    # diag hits: #{i: v_r[i] == v_s[i]}
    diag_hits = sum(1 for a, b in zip(vr, vs) if a == b)

    return prod_sum - diag_hits


def __unison_shuffled_copies_random(a, b):
    assert len(a) == len(b)
    p = np.random.permutation(len(a))
    return a[p], b[p]

def random_shuffle_and_split_random(x_train, y_train, x_test, y_test, split_index):
    x = np.append(x_train, x_test, axis=0)
    y = np.append(y_train, y_test, axis=0)

    x, y = __unison_shuffled_copies_random(x, y)

    x_train = x[:split_index, :]
    x_test = x[split_index:, :]
    y_train = y[:split_index]
    y_test = y[split_index:]

    return (x_train, y_train), (x_test, y_test)

def loadModel(fileName):
	'''
        loadModel()函数，根据文件名提取出模型theta，并返回一个n*1的矩阵
	输入:fileName文件名
	输出:一个(k*n)的矩阵,作为模型
	'''
	f=open(fileName)
	theta=[]
	for line in f.readlines():#遍历文件每一行(这里只有一行)
		tmpt=[]
		lines=line.strip().split("\t")#格式化后，用\t分割字符串
		for x in lines:
			tmpt.append(float(x))#将每一行的每一个字符串转为浮点数保存入列表中
		theta.append(tmpt)#将该行的值
	f.close()
	return np.mat(theta)

def loadData(fileName,n):
        '''
        loadData()函数，通过文件名获取文件的数据,最后输出一个m*n的矩阵,作为样本
        输入:fileName文件名
        输出:一个(m*n)的矩阵，作为样本
        '''
        f=open(fileName)
        x=[]
        for line in f.readlines():
                tmpx=[]
                lines=line.strip().split("\t")
                if len(lines) != (n-1):#对于不合格的数据不要
                        continue
                tmpx.append(1)#先加入一个常数项
                for i in lines:#加入后续的特征值
                        tmpx.append(float(i))
                x.append(tmpx)
        f.close()
        return np.mat(x)

def loadDatatrain(fileName):
    '''
    loadData()通过文件名导入训练数据
    输出:返回一个x矩阵m*n的
         返回一个y矩阵m*1的
         返回一个y的标签数目len
    '''
    f=open(fileName)
    x=[]
    y=[]
    for line in f.readlines():
        tmpX=[]
        tmpX.append(1)
        lines=line.strip().split("\t")
        for i in range(len(lines)-1):
            tmpX.append(float(lines[i]))
        y.append(int(float(lines[-1])))
        x.append(tmpX)
    f.close()
    return np.mat(x),np.mat(y).T,len(set(y))


def loadDatatrain_no1(fileName):
    '''
    loadData()通过文件名导入训练数据
    输出:返回一个x矩阵m*n的
         返回一个y矩阵m*1的
         返回一个y的标签数目len
    '''
    f=open(fileName)
    x=[]
    y=[]
    for line in f.readlines():
        tmpX=[]
        lines=line.strip().split("\t")
        for i in range(len(lines)-1):
            tmpX.append(float(lines[i]))
        y.append(int(float(lines[-1])))
        x.append(tmpX)
    f.close()
    return np.mat(x),np.mat(y).T,len(set(y))

def loadDatatrain_have1(list):
    '''
    loadData()通过文件名导入训练数据
    输出:返回一个x矩阵m*n的
         返回一个y矩阵m*1的
         返回一个y的标签数目len
    '''
    x=[]
    y=[]
    for line in list:
        tmpX=[]
        # print("line",line)
        tmpX.append(1)
        # print(tmpX)
        for i in line:
            i = i[0].tolist()
            tmpX.extend(i[0])
        y.append(line[-1])
        x.append(tmpX)
    x = np.array(x)

    return x,y



def predict(x,theta):
    '''
    predict()调用训练模型来预测结果
    输出:一个m*k的矩阵,表示的概率
    '''
    y=SRT.forecastFunction(theta,x)
    return y

def saveY(fileName,y):
    '''
    保存结果
    '''
    f=open(fileName,"w")
    m=np.shape(y)[0]
    k=np.shape(y)[1]
    for i in range(m):
        for j in range(k):
            f.write(str(y[i,j]))
            f.write("\t")
        f.write("\n")
    f.close()


def clamp(val, minimum=0, maximum=255):
    if val < minimum:
        return minimum
    if val > maximum:
        return maximum
    return val


def colorscale(hexstr, scalefactor):
    hexstr = hexstr.strip('#')

    if scalefactor < 0 or len(hexstr) != 6:
        return hexstr

    r, g, b = int(hexstr[:2], 16), int(hexstr[2:4], 16), int(hexstr[4:], 16)

    r = clamp(r * scalefactor)
    g = clamp(g * scalefactor)
    b = clamp(b * scalefactor)

    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def errorfill(x, y, yerr, color=None, alpha_fill=0.2, ax=None, fmt='-o', label=None):
    ax = ax if ax is not None else plt.gca()
    if color is None:
        color = next(ax._get_lines.prop_cycler)['color']
    if np.isscalar(yerr) or len(yerr) == len(y):
        ymin = y - yerr
        ymax = y + yerr
    elif len(yerr) == 2:
        ymin, ymax = yerr
    ax.semilogx(x, y, fmt, color=color, label=label)
    ax.fill_between(x, np.clip(ymax, 0, 1), np.clip(ymin, 0, 1), color=color, alpha=alpha_fill)


def make_keras_picklable():
    def __getstate__(self):
        model_str = ""
        with tempfile.NamedTemporaryFile(suffix='.hdf5', delete=True) as fd:
            keras.models.save_model(self, fd.name, overwrite=True)
            model_str = fd.read()
        d = { 'model_str': model_str }
        return d

    def __setstate__(self, state):
        with tempfile.NamedTemporaryFile(suffix='.hdf5', delete=True) as fd:
            fd.write(state['model_str'])
            fd.flush()
            model = keras.models.load_model(fd.name)
        self.__dict__ = model.__dict__


    cls = keras.models.Model
    cls.__getstate__ = __getstate__
    cls.__setstate__ = __setstate__

def classify_data_(X_tr, y_tr, X_val, y_val, X_te, y_te, orig_dims):
    shift_reductor = ShiftReductor(X_tr, y_tr, X_val, y_val, DimensionalityReduction.BBSDs, orig_dims, datset, dr_amount=32)
    shift_reductor_model = shift_reductor.fit_reductor()
    X_te_red = shift_reductor.reduce(shift_reductor_model, X_te)
    # print(X_te_red)
    X_tr_red = shift_reductor.reduce(shift_reductor_model, X_val)
    red = shift_reductor.reduce(shift_reductor_model, X_tr)
    return X_tr_red,X_te_red,red

def classify_data_simulation(X_tr, y_tr, X_val, y_val, X_te, y_te, orig_dims):
    shift_reductor = ShiftReductor(X_tr, y_tr, X_val, y_val, DimensionalityReduction.simulation, orig_dims, datset, dr_amount=32)
    shift_reductor_model = shift_reductor.fit_reductor()
    X_te_red = shift_reductor.reduce(shift_reductor_model, X_te)
    # print(X_te_red)
    X_tr_red = shift_reductor.reduce(shift_reductor_model, X_val)
    print(X_tr_red.shape)
    return X_tr_red,X_te_red


plt.rcParams['figure.figsize'] = (8, 10)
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
# colors = ['#87cefa', '#FFB6C1', '#9acd32', '#eee8aa', '#8470ff','#add8e6', '#625b57','#f44336', '#2196f3']
# -------------------------------------------------
# CONFIG
# -------------------------------------------------

make_keras_picklable()

datset = sys.argv[1]
test_type = sys.argv[3]

# Define results path and create directory.
path = './paper_results/'
path += test_type + '/'
path += datset + '_'
path += sys.argv[2] + '/'
if not os.path.exists(path):
    os.makedirs(path)

# Define DR methods.
dr_techniques = [DimensionalityReduction.NoRed.value, DimensionalityReduction.PCA.value, DimensionalityReduction.SRP.value, DimensionalityReduction.UAE.value, DimensionalityReduction.TAE.value, DimensionalityReduction.BBSDs.value, DimensionalityReduction.BBSDh.value]
if test_type == 'multiv':
    dr_techniques = [DimensionalityReduction.BBSDs.value]
    # dr_techniques = [DimensionalityReduction.simulation.value]
if test_type == 'univ':
    dr_techniques_plot = dr_techniques.copy()
    dr_techniques_plot.append(DimensionalityReduction.Classif.value)
else:
    dr_techniques_plot = dr_techniques.copy()

# Define test types and general test sample sizes.
test_types = [td.value for td in TestDimensionality]
if test_type == 'multiv':
    od_tests = []
    # md_tests = [MultidimensionalTest.KFN_ours_5.value,MultidimensionalTest.KFN_ours_10.value,MultidimensionalTest.KFN_ours_20.value]
    # md_tests = [MultidimensionalTest.halfKFN.value]
    md_tests = [
                # MultidimensionalTest.MMD.value,MultidimensionalTest.FR.value,MultidimensionalTest.Energy.value,
                # MultidimensionalTest.C2ST_NN.value,
                # MultidimensionalTest.AutoML.value,
                # MultidimensionalTest.LSDD.value,MultidimensionalTest.D3.value,MultidimensionalTest.KNN.value,
                # MultidimensionalTest.SmoothKNN.value,MultidimensionalTest.KFN.value,MultidimensionalTest.halfKFN.value,
                MultidimensionalTest.KFN_ours_5.value,
                # MultidimensionalTest.KFN_ours_10.value,MultidimensionalTest.KFN_ours_20.value
                ]
    # samples = [10, 20, 50, 100, 200, 500, 1000]
    # samples = [1000]
    samples = [100,200,500,1000]
    re = 20
    k = 1
    # samples = [200]

else:
    od_tests = [OnedimensionalTest.KS.value]
    md_tests = []
    # samples = [10, 20, 50, 100, 200, 500, 1000, 10000]
    samples = [30, 50, 100, 200]
difference_samples = 20

# Number of random runs to average results over.
# random_runs = 5
random_runs = 100

# Significance level.
sign_level = 0.05


# Whether to calculate accuracy for malignancy quantification.
calc_acc = True

# Define shift types.
if sys.argv[2] == 'small_gn_shift':
    shifts = ['small_gn_shift_0.1',
              'small_gn_shift_0.5',
              'small_gn_shift_1.0']
elif sys.argv[2] == 'medium_gn_shift':
    shifts = [
                'medium_gn_shift_0',
              # 'medium_gn_shift_0.01',
              # 'medium_gn_shift_0.05',
              # 'medium_gn_shift_0.1',
              # 'medium_gn_shift_0.2',
              # 'medium_gn_shift_0.3'
    ]
    # shifts = ['medium_gn_shift_0']
elif sys.argv[2] == 'large_gn_shift':
     shifts = [
               'large_gn_shift_0',
               # 'large_gn_shift_0.1',
               # 'large_gn_shift_0.05',
               # 'large_gn_shift_0.01'
     ]
    # shifts = ['large_gn_shift_0']
elif sys.argv[2] == 'adversarial_shift':
    shifts = [
           'adversarial_shift_0',
            'adversarial_shift_0.1',
            'adversarial_shift_0.05',
            'adversarial_shift_0.01'
    ]
    # shifts = ['adversarial_shift_0']
elif sys.argv[2] == 'ko_shift':
    shifts = ['ko_shift_0.1',
              'ko_shift_0.5',
              'ko_shift_1.0']
    if test_type == 'univ':
        samples = [10, 20, 50, 100, 200, 500, 1000, 9000]
elif sys.argv[2] == 'orig':
    shifts = ['rand', 'orig']
    brightness = [1.25, 0.75]
elif sys.argv[2] == 'small_image_shift':
    shifts = ['small_img_shift_0.1',
              'small_img_shift_0.5',
              'small_img_shift_1.0']
elif sys.argv[2] == 'medium_image_shift':
    shifts = ['medium_img_shift_0.1',
              'medium_img_shift_0.5',
              'medium_img_shift_1.0']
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

if datset == 'simulation':
    # samples = [100,200,500,1000]
    samples = [500]
    #导入模型
    theta222=loadModel("modelData")
    n222=np.shape(theta222)[1]
    #导入数据
    x1=loadDatatrain("testData")[0]
    y=loadDatatrain("testData")[1]
    #预测结果
    y1=predict(x1,theta222)
    #保存结果
    saveY("predicttest",y1)
    # 导入数据
    x2 = loadDatatrain("trainData")[0]
    print(x2)
    # 预测结果
    y2 = predict(x2, theta222)
    # 保存结果
    saveY("predicttrain", y2)
    x___  = loadDatatrain_no1("testData")[0] #去1
    # print(x3)
    # x4 = loadDatatrain_have1(x3) #加1
# -------------------------------------------------
# PIPELINE START
# -------------------------------------------------

# Stores p-values for all experiments of a shift class.
samples_shifts_rands_dr_tech = np.ones((len(samples), len(shifts), random_runs, len(dr_techniques_plot))) * (-1)

red_dim = -1
red_models = [None] * len(DimensionalityReduction)

# Iterate over all shifts in a shift class.
for shift_idx, shift in enumerate(shifts):

    shift_path = path + shift +'_M'+ str(re)+'k'+ str(k) + '/'
    if not os.path.exists(shift_path):
        os.makedirs(shift_path)

    # Stores p-values for a single shift.
    rand_run_p_vals = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    rand_run_mean_T = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    rand_run_power = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    rand_run_delta = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    rand_run_time = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    rand_run_p1 = np.ones((len(samples), random_runs)) * (-1)
    rand_run_p2 = np.ones((len(samples), random_runs)) * (-1)
    # print(x3)
    # rand_run_p_vals = np.ones((len(samples), len(md_tests)+9*2, random_runs)) * (-1)
    # rand_run_power = np.ones((len(samples), len(md_tests)+9*2, random_runs)) * (-1)

    # Stores accuracy values for malignancy detection.
    val_accs = np.ones((random_runs, len(samples))) * (-1)
    te_accs = np.ones((random_runs, len(samples))) * (-1)
    dcl_accs = np.ones((len(samples), random_runs)) * (-1)

    # Load data.
    if datset != "simulation":
        (X_tr_orig, y_tr_orig), (X_val_orig, y_val_orig), (X_te_orig, y_te_orig), orig_dims, nb_classes = \
            import_dataset(datset, shuffle=True)
        # (X_val_orig, y_val_orig), (X_te_orig, y_te_orig) = random_shuffle_and_split_random(X_val_orig, y_val_orig, X_te_orig, y_te_orig, len(X_val_orig))
        # (X_val_orig, y_val_orig), (X_te_orig, y_te_orig) = random_shuffle_and_split_random(X_val_orig, y_val_orig, X_te_orig, y_te_orig, len(X_val_orig))

        X_tr_orig = normalize_datapoints(X_tr_orig, 255.)
        X_te_orig = normalize_datapoints(X_te_orig, 255.)
        X_val_orig = normalize_datapoints(X_val_orig, 255.)
        print(X_tr_orig.shape,X_te_orig.shape,X_val_orig.shape)

    else:
        nb_classes = 3
        X_val_orig = loadDatatrain("trainData")[0]
        y_val_orig = loadDatatrain("testData")[1]
        X_tr_orig = loadDatatrain("trainData")[0]
        y_tr_orig = loadDatatrain("testData")[1]
        X_te_orig = loadDatatrain_no1("testData")[0]  # 去1
        # print(x___)
        y_te_orig = loadDatatrain("testData")[1]
        orig_dims = 5
        # print("X_te_orig",X_te_orig)

    # Apply shift.
    if shift == 'orig':
        print('Original')
        (X_tr_orig, y_tr_orig), (X_val_orig, y_val_orig), (
        X_te_orig, y_te_orig), orig_dims, nb_classes = import_dataset(datset)
        X_tr_orig = normalize_datapoints(X_tr_orig, 255.)
        X_te_orig = normalize_datapoints(X_te_orig, 255.)
        X_val_orig = normalize_datapoints(X_val_orig, 255.)
        X_te_1 = X_te_orig.copy()
        y_te_1 = y_te_orig.copy()
    else:
        if datset != 'simulation':
            (X_te_1, y_te_1) = apply_shift(X_te_orig, y_te_orig, shift, orig_dims, datset)
            # print(X_te_1)
        else:
            # X_te_1 = X_te_orig
            # y_te_1 = y_te_orig
            # print(4444)
            (X_te_1, y_te_1) = apply_shift(X_te_orig, y_te_orig, shift, orig_dims, datset)
            # print(X_te_1)
            X_te_1 = loadDatatrain_have1(X_te_1)[0]  # 加1
            y_val_orig = y_val_orig.reshape(-1, 1)
            X_val_orig, y_val_orig = random_shuffle(X_val_orig, y_val_orig)

    X_te_2, y_te_2 = random_shuffle(X_te_1, y_te_1)

    # max min calculate P
    if datset != 'simulation':
        X_tr_red, X_te_red, red = classify_data_(X_tr_orig, y_tr_orig, X_val_orig, y_val_orig, X_te_2,
                                        y_te_2, orig_dims)
    else:
        X_tr_red, X_te_red = classify_data_simulation(X_tr_orig, y_tr_orig, X_val_orig, y_val_orig, X_te_2,
                                            y_te_2, orig_dims)
    X_tr_red = torch.tensor(X_tr_red)
    X_te_red = torch.tensor(X_te_red)
    red = torch.tensor(red)

    p1, p2 = estimate_p1_p2(X_tr_red, nb_classes, k)

    # Average over a few random runs to quantify robustness.
    for rand_run in range(random_runs):

        print("Random run %s" % rand_run)
        # print(x___)
        rand_run_path = shift_path + str(rand_run) + '/'
        if not os.path.exists(rand_run_path):
            os.makedirs(rand_run_path)

        np.random.seed(rand_run)
        set_random_seed(rand_run)

        # Load data.
        if datset != "simulation":
            (X_tr_orig, y_tr_orig), (X_val_orig, y_val_orig), (X_te_orig, y_te_orig), orig_dims, nb_classes = \
                import_dataset(datset, shuffle=True)
            # (X_val_orig, y_val_orig), (X_te_orig, y_te_orig) = random_shuffle_and_split_random(X_val_orig, y_val_orig, X_te_orig, y_te_orig, len(X_val_orig))
            # (X_val_orig, y_val_orig), (X_te_orig, y_te_orig) = random_shuffle_and_split_random(X_val_orig, y_val_orig, X_te_orig, y_te_orig, len(X_val_orig))

            X_tr_orig = normalize_datapoints(X_tr_orig, 255.)
            X_te_orig = normalize_datapoints(X_te_orig, 255.)
            X_val_orig = normalize_datapoints(X_val_orig, 255.)

        else:
            nb_classes = 3
            X_val_orig = loadDatatrain("trainData")[0]
            y_val_orig = loadDatatrain("testData")[1]
            X_tr_orig = loadDatatrain("trainData")[0]
            y_tr_orig = loadDatatrain("testData")[1]
            X_te_orig = loadDatatrain_no1("testData")[0]  # 去1
            # print(x___)
            y_te_orig = loadDatatrain("testData")[1]
            orig_dims = 5
            # print("X_te_orig",X_te_orig)

        np.random.seed(rand_run)
        set_random_seed(rand_run)

        # Apply shift.
        if shift == 'orig':
            print('Original')
            (X_tr_orig, y_tr_orig), (X_val_orig, y_val_orig), (
                X_te_orig, y_te_orig), orig_dims, nb_classes = import_dataset(datset)
            X_tr_orig = normalize_datapoints(X_tr_orig, 255.)
            X_te_orig = normalize_datapoints(X_te_orig, 255.)
            X_val_orig = normalize_datapoints(X_val_orig, 255.)
            X_te_1 = X_te_orig.copy()
            y_te_1 = y_te_orig.copy()
        else:
            if datset != 'simulation':
                (X_te_1, y_te_1) = apply_shift(X_te_orig, y_te_orig, shift, orig_dims, datset)
                # print(X_te_1)
            else:
                # X_te_1 = X_te_orig
                # y_te_1 = y_te_orig
                # print(4444)
                (X_te_1, y_te_1) = apply_shift(X_te_orig, y_te_orig, shift, orig_dims, datset)
                # print(X_te_1)
                X_te_1 = loadDatatrain_have1(X_te_1)[0]  # 加1
                y_val_orig = y_val_orig.reshape(-1, 1)
                X_val_orig, y_val_orig = random_shuffle(X_val_orig, y_val_orig)

        X_te_22, y_te_22 = random_shuffle(X_te_1, y_te_1)
        # Check detection performance for different numbers of samples from test.
        for si, sample in enumerate(samples):

            print("Sample %s" % sample)

            sample_path = rand_run_path + str(sample) + '/'
            if not os.path.exists(sample_path):
                os.makedirs(sample_path)


            X_te_3 = X_te_22[:sample,:]
            y_te_3 = y_te_22[:sample]
            # print("y_te_3:",y_te_3)


            X_te_red_resample_list = []
            X_tr_red_resample_list = []
            for resample in range(re):
                np.random.seed((resample+1)*rand_run)
                set_random_seed((resample+1)*rand_run)

                # 对源域 (Source) 和目标域 (Target) 分别执行基于自身 X 预测分布的分层重采样
                # 这样既保证了重采样总数恒定，又完美保留了各自域的特征分布比例
                X_tr_red, y_tr_orig = random_shuffle(X_tr_red, y_val_orig)
                X_te_red, y_te_2 = random_shuffle(X_te_red, y_te_2)


                X_tr_4 = X_tr_red[:sample, :]
                y_tr_4 = y_tr_orig[:sample]
                X_te_4 = X_te_red[:sample, :]
                y_te_4 = y_te_2[:sample]
                X_tr_red_resample_list.append(X_tr_4)
                X_te_red_resample_list.append(X_te_4)

            np.random.seed(rand_run*(si+1))
            set_random_seed(rand_run*(si+1))

            # if test_type == 'multiv':
            X_val_3, y_val_3 = random_shuffle(X_val_orig, y_val_orig)
            #     X_val_3 = X_val_orig[:5000,:]
            #     y_val_3 = y_val_orig[:5000]


            X_tr_3 = np.copy(X_tr_orig)
            y_tr_3 = np.copy(y_tr_orig)
            # Detect shift.
            shift_detector = ShiftDetector(dr_techniques, test_types, od_tests, md_tests, sign_level, red_models,
                                           sample, datset)

            if datset == "simulation":
                nb_classes = 3

            # M=5
            (od_decs, ind_od_decs, ind_od_p_vals), \
                (md_decs, ind_md_decs, ind_md_p_vals, ind_md_mean_T), \
                ind_md_delta,red_dim, red_models, val_acc, te_acc, ind_md_time = shift_detector.detect_data_shift(X_tr_3,X_tr_red_resample_list, y_tr_3,
                                                                                        X_val_3, y_val_3,
                                                                                        X_te_3,X_te_red_resample_list, y_te_3,
                                                                                        orig_dims,
                                                                                        nb_classes,p1,p2,re,k)

            p1_run, p2_run = estimate_p1_p2(X_tr_4, nb_classes, k)
            print(p1_run, p2_run, )
            rand_run_p1[si, rand_run] = p1_run
            rand_run_p2[si, rand_run] = p2_run
            val_accs[rand_run, si] = val_acc
            te_accs[rand_run, si] = te_acc

            if test_type == 'multiv':
                print("Shift decision: ", ind_md_decs.flatten())
                print("Shift p-vals: ", ind_md_p_vals.flatten())
                print("Shift delta: ", ind_md_delta.flatten())

                # print(rand_run_p_vals)
                rand_run_p_vals[si,:,rand_run] = ind_md_p_vals.flatten()
                rand_run_mean_T[si, :, rand_run] = ind_md_mean_T.flatten()
                rand_run_delta[si, :, rand_run] = ind_md_delta.flatten()
                rand_run_time[si, :, rand_run] = ind_md_time.flatten()

            elif test_type == 'univ':
                print("Shift decision: ", ind_od_decs.flatten())
                print("Shift p-vals: ", ind_od_p_vals.flatten())
                
            else :
                rand_run_p_vals[si,:,rand_run] = ind_od_p_vals.flatten()
                continue

                # print("cceeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee")
                # Characterize shift via domain classifier.
                shift_locator = ShiftLocator(orig_dims, dc=DifferenceClassifier.FFNNDCL, sign_level=sign_level)
                model, score, (X_tr_dcl, y_tr_dcl, y_tr_old, X_te_dcl, y_te_dcl, y_te_old) = shift_locator.build_model(X_tr_3, y_tr_3, X_te_3, y_te_3)
                test_indices, test_perc, dec, p_val = shift_locator.most_likely_shifted_samples(model, X_te_dcl, y_te_dcl)

                # K.clear_session()

                rand_run_p_vals[si,:,rand_run] = np.append(ind_od_p_vals.flatten(), p_val)

                if datset == 'mnist':
                    samp_shape = (28,28)
                    cmap = 'gray'
                elif datset == 'cifar10' or datset == 'cifar10_1' or datset == 'coil100' or datset == 'svhn':
                    samp_shape = (32,32,3)
                    cmap = None
                elif datset == 'mnist_usps':
                    samp_shape = (16,16)
                    cmap = 'gray'

                if dec:
                    most_conf_test_indices = test_indices[test_perc > 0.8]

                    top_same_samples_path = sample_path + 'top_same'
                    if not os.path.exists(top_same_samples_path):
                        os.makedirs(top_same_samples_path)

                    rev_top_test_ind = test_indices[::-1][:difference_samples]
                    least_conf_samples = X_te_dcl[rev_top_test_ind]
                    for j in range(len(rev_top_test_ind)):
                        samp = least_conf_samples[j, :]
                        fig = plt.imshow(samp.reshape(samp_shape), cmap=cmap)
                        plt.axis('off')
                        fig.axes.get_xaxis().set_visible(False)
                        fig.axes.get_yaxis().set_visible(False)
                        plt.savefig("%s/%s.png" % (top_same_samples_path, j), bbox_inches='tight', pad_inches=0)
                        plt.clf()

                        j = j + 1

                    top_different_samples_path = sample_path + 'top_diff'
                    if not os.path.exists(top_different_samples_path):
                        os.makedirs(top_different_samFles_path)

                    if calc_acc:
                        print('-------------------')
                        print("Len of most conf: %s" % len(most_conf_test_indices))
                        print(y_te_old[most_conf_test_indices])
                        if len(most_conf_test_indices) > 0:
                            y_te_dcl_pred = shift_detector.classify_data(X_tr_3, y_tr_3, X_val_3, y_val_3,
                                                                            X_te_dcl[most_conf_test_indices],
                                                                            y_te_dcl[most_conf_test_indices],
                                                                            orig_dims, nb_classes)
                            print(y_te_dcl_pred)
                            dcl_class_acc = np.sum(np.equal(y_te_dcl_pred, y_te_old[most_conf_test_indices])
                                                    .astype(int))/len(y_te_dcl_pred)
                            dcl_accs[si,rand_run] = dcl_class_acc
                            print("dcl_class_acc: ", dcl_class_acc)
                        print('-------------------')

                    most_conf_samples = X_te_dcl[most_conf_test_indices]
                    for j in range(len(most_conf_samples)):
                        if j < difference_samples:
                            samp = most_conf_samples[j,:]
                            fig = plt.imshow(samp.reshape(samp_shape), cmap=cmap)
                            plt.axis('off')
                            fig.axes.get_xaxis().set_visible(False)
                            fig.axes.get_yaxis().set_visible(False)
                            plt.savefig("%s/test_%s.png" % (top_different_samples_path, j), bbox_inches='tight',
                                        pad_inches=0)
                            plt.clf()

                            j = j + 1
                        else:
                            break


        rand_run_power[(rand_run_p_vals < sign_level)&(rand_run_p_vals >= 0)] = 1
        rand_run_power[(rand_run_p_vals < 0) | (rand_run_p_vals >= sign_level)] = 0
        # rand_run_power[(rand_run_p_vals < 0.1) & (rand_run_p_vals >= 0)] = 1
        # rand_run_power[(rand_run_p_vals < 0) | (rand_run_p_vals >= 0.1)] = 0
        # print(rand_run_p_vals.shape, rand_run_power.shape)

        sum_power = np.sum(rand_run_power, axis=2) / random_runs

        # mean_10_power_kfn = np.mean(sum_power[:, (len(md_tests)-1):(len(md_tests)+9)], axis=1)
        # mean_10_power_halfkfn = np.mean(sum_power[:, (len(md_tests)+9):], axis=1)
        # sum_power_simple = sum_power[:,:(len(md_tests)-1)]
        # sum_power = np.insert(sum_power_simple, (len(md_tests)-1), mean_10_power_kfn, axis=1)
        # sum_power = np.insert(sum_power, len(md_tests), mean_10_power_halfkfn, axis=1)

        # print(sum_power)
        sum_time= np.sum(rand_run_time, axis=2) / random_runs

        # plt.figure(figsize=(8, 10))
        # for dr_idx, dr in enumerate(md_tests):
        #     # print(dr_idx, MultidimensionalTest(dr).name)
        #     plt.plot(np.array(samples), rand_run_power[:, dr_idx, rand_run], format[dr], color=colors[dr], marker=markers[dr],linestyle = linestyles[dr],
        #                  label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
        #
        # plt.axhline(y=sign_level, color='k')
        # plt.xlabel('Number of samples from test')
        # plt.ylabel('Type I Error')
        # # plt.ylabel('power')
        # plt.xticks(ticks=np.array(samples))
        # plt.yticks(ticks=np.linspace(0, 1, 11))
        # plt.savefig("%s/power_sample_comp_noleg.png" % rand_run_path, bbox_inches='tight')
        # plt.legend(loc=2,prop = {'size':16},ncol=2)
        # plt.savefig("%s/power_sample_comp.png" % rand_run_path, bbox_inches='tight')
        # plt.clf()
        #
        #
        # for dr_idx, dr in enumerate(md_tests):
        #
        #     plt.semilogx(np.array(samples), rand_run_p_vals[:,dr_idx,rand_run], format[dr], color=colors[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
        # plt.axhline(y=sign_level, color='k')
        # plt.xlabel('Number of samples from test')
        # plt.ylabel('$p$-value')
        # plt.savefig("%s/dr_sample_comp_noleg.png" % rand_run_path, bbox_inches='tight')
        # plt.legend()
        # plt.savefig("%s/dr_sample_comp.png" % rand_run_path, bbox_inches='tight')
        # plt.clf()

        if md_tests == [MultidimensionalTest.C2ST_NN.value]:
            np.savetxt("%s/dr_method_p_vals_c2st_only.csv" % rand_run_path, rand_run_p_vals[:, :, rand_run], delimiter=",")
            # 如果存了 time 和 delta 也一样改掉:
            np.savetxt("%s/dr_method_time_c2st_only.csv" % rand_run_path, rand_run_time[:, :, rand_run], delimiter=",")
        else:
            np.savetxt("%s/dr_method_p_vals.csv" % rand_run_path, rand_run_p_vals[:, :, rand_run], delimiter=",")
            np.savetxt("%s/dr_method_time.csv" % rand_run_path, rand_run_time[:, :, rand_run], delimiter=",")

        # seed=42
        # np.random.seed(seed)
        # set_random_seed(seed)
        #
        # for dr_idx, dr in enumerate(md_tests):
        #
        #     plt.semilogx(np.array(samples), rand_run_delta[:,dr_idx,rand_run], format[dr], color=colors[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
        # plt.axhline(y=sign_level, color='k')
        # plt.xlabel('Number of samples from test')
        # plt.ylabel('delta')
        # plt.savefig("%s/delta_sample_comp_noleg.png" % rand_run_path, bbox_inches='tight')
        # plt.legend()
        # plt.savefig("%s/delta_sample_comp.png" % rand_run_path, bbox_inches='tight')
        # plt.clf()
        #
        # np.savetxt("%s/dr_method_delta.csv" % rand_run_path, rand_run_delta[:,:,rand_run], delimiter=",")
        #
        # seed=42
        # np.random.seed(seed)
        # set_random_seed(seed)
        #
        # # plt.figure(figsize=(10, 6))
        # for dr_idx, dr in enumerate(md_tests):
        #     plt.plot(np.array(samples), rand_run_time[:, dr_idx, rand_run], format[dr], color=colors[dr],
        #              marker=markers[dr], linestyle=linestyles[dr],
        #              label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
        # plt.axhline(y=sign_level, color='k')
        # plt.xlabel('Number of samples from test')
        # plt.ylabel('CPU time')
        # # plt.ylabel('power')
        # plt.xticks(ticks=np.array(samples))
        # plt.yticks(ticks=np.linspace(0, 10, 11))
        # plt.savefig("%s/time_sample_comp_noleg.png" % rand_run_path, bbox_inches='tight')
        # plt.legend(loc=2, prop={'size': 16}, ncol=1)
        # plt.savefig("%s/time_sample_comp.png" % rand_run_path, bbox_inches='tight')
        # plt.clf()


    mean_p_vals = np.mean(rand_run_p_vals, axis=2)
    std_p_vals = np.std(rand_run_p_vals, axis=2)
    mean_delta = np.mean(rand_run_delta, axis=2)
    std_delta = np.std(rand_run_delta, axis=2)
    mean_p1 = np.mean(rand_run_p1, axis=1)
    std_p1 = np.std(rand_run_p1, axis=1)
    mean_p2 = np.mean(rand_run_p2, axis=1)
    std_p2 = np.std(rand_run_p2, axis=1)

    mean_val_accs = np.mean(val_accs, axis=0)
    std_val_accs = np.std(val_accs, axis=0)

    mean_te_accs = np.mean(te_accs, axis=0)
    std_te_accs = np.std(te_accs, axis=0)

    if calc_acc and test_type == 'univ':
        mean_dcl_accs = []
        std_dcl_accs = []
        for si, sample in enumerate(samples):
            avg_val = 0
            elem_count = 0
            elem_list = []
            for rand_run in range(random_runs):
                current_val = dcl_accs[si, rand_run]
                if current_val == -1:
                    continue
                elem_list.append(current_val)
                avg_val = avg_val + current_val
                elem_count = elem_count + 1
            std_dcl_accs.append(np.std(np.array(elem_list)))
            if elem_count > 1:
                avg_val = avg_val / elem_count
            else:
                avg_val = -1
            mean_dcl_accs.append(avg_val)

        mean_dcl_accs = np.array(mean_dcl_accs)
        std_dcl_accs = np.array(std_dcl_accs)
        smpl_array = np.array(samples)
        min_one_indices = np.where(mean_dcl_accs == -1)

        print("mean_dcl_accs: ", mean_dcl_accs)
        print("std_dcl_accs: ", std_dcl_accs)
        print("smpl_array: ", smpl_array)

        print("-----------------")

        smpl_array = np.delete(smpl_array, min_one_indices)
        mean_dcl_accs = np.delete(mean_dcl_accs, min_one_indices)
        std_dcl_accs = np.delete(std_dcl_accs, min_one_indices)

        print("mean_dcl_accs: ", mean_dcl_accs)
        print("std_dcl_accs: ", std_dcl_accs)
        print("smpl_array: ", smpl_array)

        accs = np.ones((4, len(samples))) * (-1)
        accs[0] = mean_val_accs
        accs[1] = std_val_accs
        accs[2] = mean_te_accs
        accs[3] = std_te_accs

        dcl_accs = np.ones((3, len(smpl_array))) * (-1)
        dcl_accs[0] = smpl_array
        dcl_accs[1] = mean_dcl_accs
        dcl_accs[2] = std_dcl_accs

        np.savetxt("%s/accs.csv" % shift_path, accs, delimiter=",")
        np.savetxt("%s/dcl_accs.csv" % shift_path, dcl_accs, delimiter=",")

        errorfill(np.array(samples), mean_val_accs, std_val_accs, fmt='-o', color=colors[0], label=r"$p$")
        errorfill(np.array(samples), mean_te_accs, std_te_accs, fmt='-s', color=colors[3], label=r"$q$")
        if len(smpl_array) > 0:
            errorfill(smpl_array, mean_dcl_accs, std_dcl_accs, fmt='--X', color=colors[7], label=r"Classif")
        plt.xlabel('Number of samples from test')
        plt.ylabel('Accuracy')
        plt.savefig("%s/accs.png" % shift_path, bbox_inches='tight')
        plt.legend()
        plt.savefig("%s/accs_leg.png" % shift_path, bbox_inches='tight')
        plt.clf()

    # plt.figure(figsize=(8, 10))
    for dr_idx, dr in enumerate(md_tests):
        errorfill(np.array(samples), mean_p_vals[:,dr_idx], std_p_vals[:,dr_idx], fmt=format[dr], color=colors[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    plt.axhline(y=sign_level, color='k')
    plt.xlabel('Number of samples from test')
    plt.ylabel('$p$-value')
    plt.savefig("%s/dr_sample_comp_noleg.png" % shift_path, bbox_inches='tight')
    plt.legend()
    plt.savefig("%s/dr_sample_comp.png" % shift_path, bbox_inches='tight')
    plt.clf()

    for dr_idx, dr in enumerate(md_tests):
        errorfill(np.array(samples), mean_delta[:,dr_idx], std_delta[:,dr_idx], fmt=format[dr], color=colors[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    plt.axhline(y=sign_level, color='k')
    plt.xlabel('Number of samples from test')
    plt.ylabel('delta')
    plt.savefig("%s/delta_sample_comp_noleg.png" % shift_path, bbox_inches='tight')
    plt.legend()
    plt.savefig("%s/delta_sample_comp.png" % shift_path, bbox_inches='tight')
    plt.clf()

    # rand_run_power = np.ones((len(samples), len(md_tests), random_runs)) * (-1)
    # rand_run_power[rand_run_p_vals < 0.05] = 1
    # sum_power = np.sum(rand_run_power, axis=2) / random_runs

    # print(rand_run_power,sum_power)
    # for dr_idx, dr in enumerate(md_tests):
    #     rand_run_power[rand_run_p_vals<0.05]=1
    #     sum_power = np.sum(rand_run_power,axis=2)/random_runs

    for dr_idx, dr in enumerate(md_tests):
        plt.plot(np.array(samples), sum_power[:,dr_idx], format[dr], color=colors[dr], marker=markers[dr], linestyle = linestyles[dr], label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    plt.axhline(y=sign_level, color='k')
    plt.xlabel('Number of samples from test')
    plt.ylabel('Type I Error')
    # plt.ylabel('power')
    plt.xticks(ticks=np.array(samples))
    plt.yticks(ticks=np.linspace(0, 1, 11))
    plt.savefig("%s/power_sample_comp_noleg.png" % shift_path, bbox_inches='tight')
    plt.legend(loc=2,prop = {'size':16},ncol=2)
    plt.savefig("%s/power_sample_comp.png" % shift_path, bbox_inches='tight')
    plt.clf()


    for dr_idx, dr in enumerate(md_tests):
        errorfill(np.array(samples), mean_p_vals[:,dr_idx], std_p_vals[:,dr_idx], fmt=format[dr], color=colors[dr])
        plt.xlabel('Number of samples from test')
        plt.ylabel('$p$-value')
        plt.axhline(y=sign_level, color='k', label='sign_level')
        plt.savefig("%s/conf.png" % shift_path, bbox_inches='tight')
        plt.clf()

    for dr_idx, dr in enumerate(md_tests):
        errorfill(np.array(samples), mean_delta[:,dr_idx], std_delta[:,dr_idx], fmt=format[dr], color=colors[dr])
        plt.xlabel('Number of samples from test')
        plt.ylabel('delta')
        plt.axhline(y=sign_level, color='k', label='sign_level')
        plt.savefig("%s/conf_delta.png" % shift_path, bbox_inches='tight')
        plt.clf()

    # plt.figure(figsize=(10, 6))
    for dr_idx, dr in enumerate(md_tests):
        # plt.figure(figsize=(8, 6))
        plt.plot(np.array(samples), sum_time[:,dr_idx], format[dr], color=colors[dr], marker=markers[dr], linestyle = linestyles[dr],
                 label="%s" % MultidimensionalTest_name(MultidimensionalTest(dr).name))
    plt.axhline(y=sign_level, color='k')
    plt.xlabel('Number of samples from test')
    plt.ylabel('CPU time')
    # plt.ylabel('power')
    plt.xticks(ticks=np.array(samples))
    plt.yticks(ticks=np.linspace(0, 10, 11))
    plt.savefig("%s/time_sample_comp_noleg.png" % shift_path, bbox_inches='tight')
    plt.legend(loc=2,prop = {'size':16},ncol=1)
    plt.savefig("%s/time_sample_comp.png" % shift_path, bbox_inches='tight')
    plt.clf()

    np.savetxt("%s/mean_p_vals.csv" % shift_path, mean_p_vals, delimiter=",")
    np.savetxt("%s/std_p_vals.csv" % shift_path, std_p_vals, delimiter=",")
    np.savetxt("%s/mean_delta.csv" % shift_path, mean_delta, delimiter=",")
    np.savetxt("%s/std_delta.csv" % shift_path, std_delta, delimiter=",")
    np.savetxt("%s/mean_power_vals.csv" % shift_path, sum_power, delimiter=",")
    np.savetxt("%s/mean_p1.csv" % shift_path, mean_p1, delimiter=",")
    np.savetxt("%s/std_p1.csv" % shift_path, std_p1, delimiter=",")
    np.savetxt("%s/mean_p2.csv" % shift_path, mean_p2, delimiter=",")
    np.savetxt("%s/std_p2.csv" % shift_path, std_p2, delimiter=",")
    # np.savetxt("%s/std_power_vals.csv" % shift_path, std_p_vals, delimiter=",")

    for dr_idx, dr in enumerate(dr_techniques_plot):
        samples_shifts_rands_dr_tech[:,shift_idx,:,dr_idx] = rand_run_p_vals[:,dr_idx,:]

    np.save("%s/samples_shifts_rands_dr_tech.npy" % (path), samples_shifts_rands_dr_tech)

    # for si, sample in enumerate(samples):
    #     for i, M_name in enumerate([5, 10, 20]):
    #         # 1. 提取数据：取第 si 个样本大小，第二个维度的最后一个索引 (-1)，第三维度的所有数据
    #         data_to_plot = rand_run_mean_T[si, (-i-1), :]
    #         np.savetxt("%s/%s_%s_%s_%s_mean_T.csv" % (shift_path, test_type, datset, si, M_name), data_to_plot,
    #                    delimiter=",")
    #         plt.figure(figsize=(6, 6))
    #
    #         # 绘制 Q-Q 图：检验是否符合 Theorem 3.2 描述的正态分布
    #         # 根据论文，Bootstrap 均值应趋于 N(μ, σ²/M)
    #         res = stats.probplot(data_to_plot, dist="norm", plot=plt)
    #
    #         # 自定义样式使其符合论文插图风格
    #         line = plt.gca().get_lines()[1]
    #         line.set_color('red')  # 理论参考线设为红色
    #         line.set_linewidth(2)
    #         dots = plt.gca().get_lines()[0]
    #         dots.set_markerfacecolor('none')  # 样本点设为空心
    #         dots.set_markeredgecolor('blue')
    #         dots.set_alpha(0.6)
    #
    #         plt.title(" ", fontsize=14)
    #         plt.xlabel("Theoretical Quantiles", fontsize=16)
    #         plt.ylabel("Ordered Bootstrap Mean Statistics", fontsize=16)
    #
    #         # 5. 显示网格和布局优化
    #         plt.grid(True, linestyle='--', alpha=0.7)
    #         # plt.tight_layout()
    #         plt.savefig("%s/QQ_halfkfn_bootstrap_%s_%s_%s_%s.png" % (shift_path, test_type, datset, sample, M_name),
    #                     bbox_inches='tight')
    #         plt.clf()

for dr_idx, dr in enumerate(dr_techniques_plot):
    #print(dr_techniques_plot,dr,colors[dr])
    dr_method_results = samples_shifts_rands_dr_tech[:,:,:,dr_idx]

    mean_p_vals = np.mean(dr_method_results, axis=2)
    std_p_vals = np.std(dr_method_results, axis=2)
    # mean_delta = np.mean(dr_method_results, axis=2)
    # std_delta = np.std(dr_method_results, axis=2)

    for idx, shift in enumerate(shifts):
        errorfill(np.array(samples), mean_p_vals[:, idx], std_p_vals[:, idx], fmt=linestyles[idx]+markers[dr], color=colorscale(colors[dr],brightness[idx]), label="%s" % shift.replace('_', '\\_'))
    plt.xlabel('Number of samples from test')
    plt.ylabel('$p$-value')
    plt.axhline(y=sign_level, color='k')
    plt.savefig("%s/p_conf_noleg.png" % path, bbox_inches='tight')
    plt.legend()
    plt.savefig("%s/p_conf.png" % path, bbox_inches='tight')
    plt.clf()

np.save("%s/samples_shifts_rands_dr_tech.npy" % (path), samples_shifts_rands_dr_tech)
