# -------------------------------------------------
# IMPORTS
# -------------------------------------------------

import numpy as np
import scipy.io
from math import ceil
from tensorflow import set_random_seed
from keras.datasets import mnist, cifar10, cifar100, boston_housing, fashion_mnist
from keras.preprocessing.image import ImageDataGenerator
import csv
import torch
# -------------------------------------------------
# DATA UTILS
# -------------------------------------------------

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



def __unison_shuffled_copies(a, b):
    assert len(a) == len(b)
    np.random.seed(42)
    set_random_seed(42)
    p = np.random.permutation(len(a))
    return a[p], b[p]

def __unison_shuffled_copies_random(a, b):
    assert len(a) == len(b)
    p = np.random.permutation(len(a))
    return a[p], b[p]

def normalize_datapoints(x, factor):
    x = x.astype('float32') / factor
    return x


def random_shuffle(x, y):
    x, y = __unison_shuffled_copies_random(x, y)
    return x, y



def random_shuffle_and_split(x_train, y_train, x_test, y_test, split_index):
    x = np.append(x_train, x_test, axis=0)
    y = np.append(y_train, y_test, axis=0)

    x, y = __unison_shuffled_copies(x, y)

    x_train = x[:split_index, :]
    x_test = x[split_index:, :]
    y_train = y[:split_index]
    y_test = y[split_index:]

    return (x_train, y_train), (x_test, y_test)

def random_shuffle_and_split_random(x_train, y_train, x_test, y_test, split_index):
    x = np.append(x_train, x_test, axis=0)
    y = np.append(y_train, y_test, axis=0)

    x, y = __unison_shuffled_copies_random(x, y)

    x_train = x[:split_index, :]
    x_test = x[split_index:, :]
    y_train = y[:split_index]
    y_test = y[split_index:]

    return (x_train, y_train), (x_test, y_test)

def import_dataset(dataset, shuffle=True):
    x_train, y_train, x_test, y_test = None, None, None, None
    external_dataset_path = './datasets/'
    nb_classes = 10
    if dataset == 'boston':
        (x_train, y_train), (x_test, y_test) = boston_housing.load_data()
    elif dataset == 'simulation':
        nb_classes = 3
        x_train = loadDatatrain("trainData")[0]
        y_train = loadDatatrain("trainData")[1]
        x_test = loadDatatrain("testData")[0]
        y_test = loadDatatrain("testData")[1]
    elif dataset == 'mnist':
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        # print(x_test,x_train)
        x_train = x_train.reshape(len(x_train), 28, 28, 1)
        x_test = x_test.reshape(len(x_test), 28, 28, 1)
    elif dataset == 'mnist_adv':
        (x_train, y_train), (_, _) = mnist.load_data()
        x_test = np.loadtxt(external_dataset_path + 'mnist_X_adversarial.csv', delimiter=',')
        y_test = np.loadtxt(external_dataset_path + 'mnist_y_adversarial.csv', delimiter=',')
    elif dataset == 'cifar10':
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    elif dataset == 'cifar10_1':
        (x_train, y_train), (_, _) = cifar10.load_data()
        x_test = np.load(external_dataset_path + 'cifar10_1_v6_X.npy')
        y_test = np.load(external_dataset_path + 'cifar10_1_v6_y.npy')
        y_test = y_test.reshape((len(y_test),1))
    elif dataset == 'cifar10_adv':
        (x_train, y_train), (_, _) = cifar10.load_data()
        x_test = np.load(external_dataset_path + 'cifar10_adv_img.npy')
        y_test = np.load(external_dataset_path + 'cifar10_adv_label.npy')
        y_test = np.argmax(y_test, axis=1)
    elif dataset == 'cifar100':
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
    elif dataset == 'fashion_mnist':
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        x_train = x_train.reshape(len(x_train), 28, 28, 1)
        x_test = x_test.reshape(len(x_test), 28, 28, 1)
    elif dataset == 'svhn':
        train = scipy.io.loadmat(external_dataset_path + 'svhn_train.mat')
        x_train = train['X']
        x_train = np.moveaxis(x_train, -1, 0)
        y_train = train['y']
        y_train[y_train == 10] = 0
        test = scipy.io.loadmat(external_dataset_path + 'svhn_test.mat')
        x_test = test['X']
        x_test = np.moveaxis(x_test, -1, 0)
        y_test = test['y']
        y_test[y_test == 10] = 0
    elif dataset == 'stl10':
        train = scipy.io.loadmat(external_dataset_path + 'stl10_train.mat')
        x_train = train['X']
        x_train = x_train.reshape(len(x_train), 96, 96, 3)
        y_train = train['y']
        y_train[y_train == 10] = 0
        test = scipy.io.loadmat(external_dataset_path + 'stl10_test.mat')
        x_test = test['X']
        x_test = x_test.reshape(len(x_test), 96, 96, 3)
        y_test = test['y']
        y_test[y_test == 10] = 0
    elif dataset == 'mnist_usps':
        data = scipy.io.loadmat(external_dataset_path + 'MNIST_vs_USPS.mat')
        x_train = data['X_src'].T
        x_test = data['X_tar'].T
        y_train = data['Y_src']
        y_test = data['Y_tar']

        y_train[y_train == 10] = 0
        y_test[y_test == 10] = 0

        x_train = x_train.reshape((len(x_train), 16, 16, 1))
        x_test = x_test.reshape((len(x_test), 16, 16, 1))

        x_train = x_train.astype(np.float32)
        x_test = x_test.astype(np.float32)
    elif dataset == 'coil100':
        x = np.load(external_dataset_path + 'coil100_X.npy')
        y = np.load(external_dataset_path + 'coil100_y.npy')
        
        cats = 100
        nb_classes = cats
        samples_per_cat = 72
        
        x = x[:cats * samples_per_cat,:]
        y = y[:cats * samples_per_cat]
        
        img_size = 32
        img_channels = 3
        train_samples_per_cat = 72 * 2 // 3
        train_samples = train_samples_per_cat * cats
        test_samples_per_cat = samples_per_cat - train_samples_per_cat
        test_samples = test_samples_per_cat * cats
        
        x_train = np.ones((train_samples , img_size, img_size, img_channels)) * (-1)
        y_train = np.ones(train_samples) * (-1)
        x_test = np.ones((test_samples , img_size, img_size, img_channels)) * (-1)
        y_test = np.ones(test_samples) * (-1)
        
        i = 0
        j = 0
        while i < len(x):
            x_train[i:i+train_samples_per_cat] = x[j:j+train_samples_per_cat]
            y_train[i:i+train_samples_per_cat] = y[j:j+train_samples_per_cat]
            i = i + train_samples_per_cat
            j = j + samples_per_cat
            
        i = 0
        j = 0
        while i < len(x):
            x_test[i:i+test_samples_per_cat] = x[j+train_samples_per_cat:j+samples_per_cat]
            y_test[i:i+test_samples_per_cat] = y[j+train_samples_per_cat:j+samples_per_cat]
            i = i + test_samples_per_cat
            j = j + samples_per_cat

    if shuffle :
        (x_train, y_train), (x_test, y_test) = random_shuffle_and_split(x_train, y_train, x_test, y_test, len(x_train))

    if dataset == 'mnist_usps':
        x_test = x_test[:1000,:]
        y_test = y_test[:1000]    

    # Add 3-way split
    x_train_spl = np.split(x_train, [len(x_train) - len(x_test)])
    y_train_spl = np.split(y_train, [len(y_train) - len(y_test)])
    x_train = x_train_spl[0]
    x_val = x_train_spl[1]
    y_train = y_train_spl[0]
    y_val = y_train_spl[1]


    orig_dims = x_train.shape[1:]

    # if dataset=="fashion_mnist":
    #     (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))
    if dataset == "cifar10":
        (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))
        (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))
        # (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))
    # else:
    #     (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))
    #     (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))

    # Reshape to matrix form
    x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
    x_val = x_val.reshape((len(x_val), np.prod(x_val.shape[1:])))
    x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))
    y_train = y_train.reshape(len(y_train))
    y_val = y_val.reshape(len(y_val))
    y_test = y_test.reshape(len(y_test))
    if dataset == 'simulation':
        x_test = x_test[:, 1:]
        y_test = np.array(y_test)
        y_test = y_test.flatten()

    return (x_train, y_train), (x_val, y_val), (x_test, y_test), orig_dims, nb_classes


def import_dataset_for_bootstrap(dataset, shuffle=True):
    x_train, y_train, x_test, y_test = None, None, None, None
    external_dataset_path = './datasets/'
    nb_classes = 10
    if dataset == 'boston':
        (x_train, y_train), (x_test, y_test) = boston_housing.load_data()
    elif dataset == 'simulation':
        nb_classes = 3
        x_train = loadDatatrain("trainData")[0]
        y_train = loadDatatrain("trainData")[1]
        x_test = loadDatatrain("testData")[0]
        y_test = loadDatatrain("testData")[1]
    elif dataset == 'mnist':
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        # print(x_test,x_train)
        x_train = x_train.reshape(len(x_train), 28, 28, 1)
        x_test = x_test.reshape(len(x_test), 28, 28, 1)
    elif dataset == 'mnist_adv':
        (x_train, y_train), (_, _) = mnist.load_data()
        x_test = np.loadtxt(external_dataset_path + 'mnist_X_adversarial.csv', delimiter=',')
        y_test = np.loadtxt(external_dataset_path + 'mnist_y_adversarial.csv', delimiter=',')
    elif dataset == 'cifar10':
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    elif dataset == 'cifar10_1':
        (x_train, y_train), (_, _) = cifar10.load_data()
        x_test = np.load(external_dataset_path + 'cifar10_1_v6_X.npy')
        y_test = np.load(external_dataset_path + 'cifar10_1_v6_y.npy')
        y_test = y_test.reshape((len(y_test), 1))
    elif dataset == 'cifar10_adv':
        (x_train, y_train), (_, _) = cifar10.load_data()
        x_test = np.load(external_dataset_path + 'cifar10_adv_img.npy')
        y_test = np.load(external_dataset_path + 'cifar10_adv_label.npy')
        y_test = np.argmax(y_test, axis=1)
    elif dataset == 'cifar100':
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
    elif dataset == 'fashion_mnist':
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        x_train = x_train.reshape(len(x_train), 28, 28, 1)
        x_test = x_test.reshape(len(x_test), 28, 28, 1)
    elif dataset == 'svhn':
        train = scipy.io.loadmat(external_dataset_path + 'svhn_train.mat')
        x_train = train['X']
        x_train = np.moveaxis(x_train, -1, 0)
        y_train = train['y']
        y_train[y_train == 10] = 0
        test = scipy.io.loadmat(external_dataset_path + 'svhn_test.mat')
        x_test = test['X']
        x_test = np.moveaxis(x_test, -1, 0)
        y_test = test['y']
        y_test[y_test == 10] = 0
    elif dataset == 'stl10':
        train = scipy.io.loadmat(external_dataset_path + 'stl10_train.mat')
        x_train = train['X']
        x_train = x_train.reshape(len(x_train), 96, 96, 3)
        y_train = train['y']
        y_train[y_train == 10] = 0
        test = scipy.io.loadmat(external_dataset_path + 'stl10_test.mat')
        x_test = test['X']
        x_test = x_test.reshape(len(x_test), 96, 96, 3)
        y_test = test['y']
        y_test[y_test == 10] = 0
    elif dataset == 'mnist_usps':
        data = scipy.io.loadmat(external_dataset_path + 'MNIST_vs_USPS.mat')
        x_train = data['X_src'].T
        x_test = data['X_tar'].T
        y_train = data['Y_src']
        y_test = data['Y_tar']

        y_train[y_train == 10] = 0
        y_test[y_test == 10] = 0

        x_train = x_train.reshape((len(x_train), 16, 16, 1))
        x_test = x_test.reshape((len(x_test), 16, 16, 1))

        x_train = x_train.astype(np.float32)
        x_test = x_test.astype(np.float32)
    elif dataset == 'coil100':
        x = np.load(external_dataset_path + 'coil100_X.npy')
        y = np.load(external_dataset_path + 'coil100_y.npy')

        cats = 100
        nb_classes = cats
        samples_per_cat = 72

        x = x[:cats * samples_per_cat, :]
        y = y[:cats * samples_per_cat]

        img_size = 32
        img_channels = 3
        train_samples_per_cat = 72 * 2 // 3
        train_samples = train_samples_per_cat * cats
        test_samples_per_cat = samples_per_cat - train_samples_per_cat
        test_samples = test_samples_per_cat * cats

        x_train = np.ones((train_samples, img_size, img_size, img_channels)) * (-1)
        y_train = np.ones(train_samples) * (-1)
        x_test = np.ones((test_samples, img_size, img_size, img_channels)) * (-1)
        y_test = np.ones(test_samples) * (-1)

        i = 0
        j = 0
        while i < len(x):
            x_train[i:i + train_samples_per_cat] = x[j:j + train_samples_per_cat]
            y_train[i:i + train_samples_per_cat] = y[j:j + train_samples_per_cat]
            i = i + train_samples_per_cat
            j = j + samples_per_cat

        i = 0
        j = 0
        while i < len(x):
            x_test[i:i + test_samples_per_cat] = x[j + train_samples_per_cat:j + samples_per_cat]
            y_test[i:i + test_samples_per_cat] = y[j + train_samples_per_cat:j + samples_per_cat]
            i = i + test_samples_per_cat
            j = j + samples_per_cat

    if shuffle:
        (x_train, y_train), (x_test, y_test) = random_shuffle_and_split(x_train, y_train, x_test, y_test, len(x_train))
        #print(np.mean(y_test))

    if dataset == 'mnist_usps':
        x_test = x_test[:1000, :]
        y_test = y_test[:1000]

        # Add 3-way split
    x_train_spl = np.split(x_train, [len(x_train) - len(x_test)])
    y_train_spl = np.split(y_train, [len(y_train) - len(y_test)])
    x_train = x_train_spl[0]
    x_val = x_train_spl[1]
    y_train = y_train_spl[0]
    y_val = y_train_spl[1]

    orig_dims = x_train.shape[1:]

    if shuffle:
        (x_val, y_val), (x_test, y_test) = random_shuffle_and_split_random(x_val, y_val, x_test, y_test, len(x_val))

    # Reshape to matrix form
    x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
    x_val = x_val.reshape((len(x_val), np.prod(x_val.shape[1:])))
    x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))
    y_train = y_train.reshape(len(y_train))
    y_val = y_val.reshape(len(y_val))
    y_test = y_test.reshape(len(y_test))
    if dataset == 'simulation':
        x_test = x_test[:, 1:]
        y_test = np.array(y_test)
        y_test = y_test.flatten()

    x_all = np.concatenate((x_train,x_val, x_test), axis=0)
    y_all = np.concatenate((y_train,y_val, y_test))
    return (x_train, y_train), (x_val, y_val), (x_test, y_test),(x_all, y_all), orig_dims, nb_classes


# Merge clean and perturbed data based on given percentage.
def data_subset(X_orig, y_orig, x_altered, y_altered, delta=1.0):
    x_clean = X_orig.copy()
    y_clean = y_orig.copy()
    indices = np.random.choice(x_clean.shape[0], ceil(x_clean.shape[0] * delta), replace=False)
    indices_altered = np.random.choice(x_altered.shape[0], ceil(x_clean.shape[0] * delta), replace=False)
    x_clean[indices, :] = x_altered[indices_altered, :]
    y_clean[indices] = y_altered[indices_altered]

    return x_clean, y_clean, indices


# Perform image perturbations.
def image_generator(x, orig_dims, rot_range, width_range, height_range, shear_range, zoom_range, horizontal_flip, vertical_flip, delta=1.0):
    indices = np.random.choice(x.shape[0], ceil(x.shape[0] * delta), replace=False)
    datagen = ImageDataGenerator(rotation_range=rot_range,
                                 width_shift_range=width_range,
                                 height_shift_range=height_range,
                                 shear_range=shear_range,
                                 zoom_range=zoom_range,
                                 horizontal_flip=horizontal_flip,
                                 vertical_flip=vertical_flip,
                                 fill_mode="nearest")
    x_mod = x[indices, :]
    for idx in range(len(x_mod)):
        img_sample = x_mod[idx, :].reshape(orig_dims)
        mod_img_sample = datagen.flow(np.array([img_sample]), batch_size=1)[0]
        x_mod[idx, :] = mod_img_sample.reshape(np.prod(mod_img_sample.shape))
    x[indices, :] = x_mod
    
    return x, indices


def gaussian_noise(x, noise_amt, normalization=1.0, clip=True):
    noise = np.random.normal(0, noise_amt / normalization, (x.shape[0], x.shape[1]))
    if clip:
        return np.clip(x + noise, 0., 1.)
    else:
        return x + noise


def gaussian_noise_subset(x, noise_amt, normalization=1.0, delta_total=1.0, clip=True):
    indices = np.random.choice(x.shape[0], ceil(x.shape[0] * delta_total), replace=False)
    x_mod = x[indices, :]
    # print(x_mod)
    noise = np.random.normal(0, noise_amt / normalization, (x_mod.shape[0], x_mod.shape[1]))
    if clip:
        x_mod = np.clip(x_mod + noise, 0., 1.)
    else:
        x_mod = x_mod + noise
    x[indices, :] = x_mod
    return x, indices

def gaussian_noise_subset_simulation(x, noise_amt, normalization=1.0, delta_total=1.0, clip=True):
    indices = np.random.choice(x.shape[0], ceil(x.shape[0] * delta_total), replace=False)
    x_mod = x[indices, :]
    noise = np.random.normal(0, noise_amt / normalization, (x_mod.shape[0], x_mod.shape[1]))
    # print(noise)
    # if clip:
    #    x_mod = np.clip(x_mod + noise, 0., 1.)
    # else:
    #    x_mod = x_mod + noise
    x_mod = x_mod + noise
    # print(x_mod)
    x[indices, :] = x_mod
    return x, indices

def gaussian_noise_cifar10(x, noise_amt, normalization=1.0, delta_total=1.0, clip=False):
    indices = np.random.choice(x.shape[0], ceil(x.shape[0] * delta_total), replace=False)
    x_mod = x[indices, :]
    # print(x)
    noise = np.random.normal(0, noise_amt / normalization, (x_mod.shape[0], x_mod.shape[1]))
    if clip:
        x_mod = np.clip(x_mod + noise, 0., 1.)
    else:
        x_mod = x_mod + noise
    # print(x[indices, :],x_mod)
    x[indices, :] = x_mod
    return x, indices

# Remove instances of a single class.
def knockout_shift(x, y, cl, delta):
    del_indices = np.where(y == cl)[0]
    until_index = ceil(delta * len(del_indices))
    if until_index % 2 != 0:
        until_index = until_index + 1
    del_indices = del_indices[:until_index]
    x = np.delete(x, del_indices, axis=0)
    y = np.delete(y, del_indices, axis=0)
    return x, y


# Remove all classes except for one via multiple knock-out.
def only_one_shift(X, y, c):
    I = len(np.unique(y))
    i = 0
    while i < I:
        if i == c:
            i = i + 1
            continue
        X, y = knockout_shift(X, y, i, 1.0)
        i = i + 1
    return X, y


def estimate_p1_p2(X_tr_red, nb_classes, k):
    """
    计算基于最远邻 (Farthest Neighbors) 的结构概率 p1 和 p2。

    参数:
    - X_tr_red: 降维后的特征矩阵 (可以是 numpy.ndarray 或 torch.Tensor，形状为 [n_samples, n_features])
    - nb_classes: 类别总数
    - k: 寻找的最远邻居个数

    返回:
    - p1 (float): 互为最远邻的概率
    - p2 (float): 共享最远邻的概率
    """
    # 1. 数据类型安全处理：统一输入为 Tensor，并创建 NumPy 副本以备矩阵运算
    if not isinstance(X_tr_red, torch.Tensor):
        X_tr_red_tensor = torch.tensor(X_tr_red, dtype=torch.float32)
        X_tr_red_np = np.array(X_tr_red)
    else:
        X_tr_red_tensor = X_tr_red.float()
        X_tr_red_np = X_tr_red.cpu().numpy()

    # 提取伪标签 (最大值所在的维度索引)
    max_indices = np.argmax(X_tr_red_np, axis=1)

    p1 = 0.0
    p2 = 0.0
    n_total = len(X_tr_red_np)

    # ---------------------------------------------------------
    # 分支 1：寻找 1 个最远邻 (空间二分阈值法)
    # ---------------------------------------------------------
    if k == 2:
        for loc in range(nb_classes):
            # 提取属于当前类别的样本索引
            rows_with_max_at_first_position = np.where(max_indices == loc)[0]
            if len(rows_with_max_at_first_position) == 0:
                continue

            red_loc = X_tr_red_tensor[rows_with_max_at_first_position, :]

            # 【优化】直接使用切片提取一维数据，替代原本的 for i in range(...) 循环
            sample_one_dimension = red_loc[:, loc]

            max_val = torch.max(sample_one_dimension)
            min_val = torch.min(sample_one_dimension)
            threshold = (max_val + min_val) / 2

            # 统计落在阈值两侧的数量
            alpha_1 = torch.sum(sample_one_dimension < threshold).float()
            alpha_2 = torch.sum(sample_one_dimension >= threshold).float()

            # 计算局部 p2 (加入分母防零除保护)
            denom = (alpha_1 + alpha_2) * (alpha_1 + alpha_2 - 1)
            p2_loc = 0.0
            if denom > 0:
                p2_loc = (alpha_1 * (alpha_1 - 1) + alpha_2 * (alpha_2 - 1)) / denom

            # 计算类别占比权重 q_
            q_ = (red_loc.shape[0] / n_total) ** 2
            p2 += p2_loc * q_

    # ---------------------------------------------------------
    # 分支 2：寻找 k 个最远邻 (距离矩阵与图邻接矩阵法)
    # ---------------------------------------------------------
    else:
        p1_count = np.zeros((k, k))
        p2_count = np.zeros((k, k))

        for cls in range(nb_classes):
            p1_counts_loc = np.zeros((k, k))
            p2_counts_loc = np.zeros((k, k))

            # 提取同类样本
            cls_idx = np.where(max_indices == cls)[0]
            n_cls = len(cls_idx)
            if n_cls <= k:
                continue  # 样本数太少无法找 k 个最远邻

            cls_features = X_tr_red_np[cls_idx]

            # 计算类内欧氏距离矩阵 dist[i, j] = ||Yi - Yj||
            dist_matrix = np.sqrt(((cls_features[:, np.newaxis, :] - cls_features[np.newaxis, :, :]) ** 2).sum(axis=2))

            # 寻找每个样本的前 k 个最远邻居的相对索引
            fn_indices = np.argsort(-dist_matrix, axis=1)[:, :k]

            # 统计 p1(r, s): 互为最远邻
            for r in range(k):
                for s in range(k):
                    M_r = np.zeros((n_cls, n_cls))
                    M_r[np.arange(n_cls), fn_indices[:, r]] = 1

                    M_s = np.zeros((n_cls, n_cls))
                    M_s[np.arange(n_cls), fn_indices[:, s]] = 1

                    p1_counts_loc[r, s] += np.sum(M_r * M_s.T)

            # 统计 p2(r, s): 共享最远邻
            for r in range(k):
                v_r = fn_indices[:, r]
                for s in range(k):
                    v_s = fn_indices[:, s]

                    # 【优化】使用纯 NumPy 实现排除对角线的共享邻居统计
                    shared_mask = (v_r[:, np.newaxis] == v_s[np.newaxis, :])
                    np.fill_diagonal(shared_mask, False)  # 排除 i == j 的自身对比
                    p2_counts_loc[r, s] = np.sum(shared_mask)

            # 累加各类的计数
            p1_count += p1_counts_loc
            p2_count += p2_counts_loc

        # 【修复】将总对数计算和均值求解移至类循环的外部
        total_pairs = n_total * (n_total - 1)
        if total_pairs > 0:
            p1_matrix = p1_count / total_pairs
            p2_matrix = p2_count / total_pairs
            p1 = np.mean(p1_matrix)
            p2 = np.mean(p2_matrix)
    print(p1_count)
    return float(p1), float(p2)
# def loadModel(fileName):
#     '''
#         loadModel()函数，根据文件名提取出模型theta，并返回一个n*1的矩阵
#     输入:fileName文件名
#     输出:一个(k*n)的矩阵,作为模型
#     '''
#     f = open(fileName)
#     theta = []
#     for line in f.readlines():  # 遍历文件每一行(这里只有一行)
#         tmpt = []
#         lines = line.strip().split("\t")  # 格式化后，用\t分割字符串
#         for x in lines:
#             tmpt.append(float(x))  # 将每一行的每一个字符串转为浮点数保存入列表中
#         theta.append(tmpt)  # 将该行的值
#     f.close()
#     return np.mat(theta)
#
#
# def loadData(fileName, n):
#     '''
#     loadData()函数，通过文件名获取文件的数据,最后输出一个m*n的矩阵,作为样本
#     输入:fileName文件名
#     输出:一个(m*n)的矩阵，作为样本
#     '''
#     f = open(fileName)
#     x = []
#     for line in f.readlines():
#         tmpx = []
#         lines = line.strip().split("\t")
#         if len(lines) != (n - 1):  # 对于不合格的数据不要
#             continue
#         tmpx.append(1)  # 先加入一个常数项
#         for i in lines:  # 加入后续的特征值
#             tmpx.append(float(i))
#         x.append(tmpx)
#     f.close()
#     return np.mat(x)
#
#
# def loadDatatrain(fileName):
#     '''
#     loadData()通过文件名导入训练数据
#     输出:返回一个x矩阵m*n的
#          返回一个y矩阵m*1的
#          返回一个y的标签数目len
#     '''
#     f = open(fileName)
#     x = []
#     y = []
#     for line in f.readlines():
#         tmpX = []
#         tmpX.append(1)
#         lines = line.strip().split("\t")
#         for i in range(len(lines) - 1):
#             tmpX.append(float(lines[i]))
#         y.append(int(float(lines[-1])))
#         x.append(tmpX)
#     f.close()
#     return np.mat(x), np.mat(y).T, len(set(y))


def loadDatatrain_no1(fileName):
    '''
    loadData()通过文件名导入训练数据
    输出:返回一个x矩阵m*n的
         返回一个y矩阵m*1的
         返回一个y的标签数目len
    '''
    f = open(fileName)
    x = []
    y = []
    for line in f.readlines():
        tmpX = []
        lines = line.strip().split("\t")
        for i in range(len(lines) - 1):
            tmpX.append(float(lines[i]))
        y.append(int(float(lines[-1])))
        x.append(tmpX)
    f.close()
    return np.mat(x), np.mat(y).T, len(set(y))


def loadDatatrain_have1(list):
    '''
    loadData()通过文件名导入训练数据
    输出:返回一个x矩阵m*n的
         返回一个y矩阵m*1的
         返回一个y的标签数目len
    '''
    x = []
    y = []
    for line in list:
        tmpX = []
        tmpX.append(1)
        for i in line:
            i = i[0].tolist()
            tmpX.extend(i[0])
        y.append(line[-1])
        x.append(tmpX)
    x = np.array(x)

    return x, y


def predict(x,theta):
    '''
    predict()调用训练模型来预测结果
    输出:一个m*k的矩阵,表示的概率
    '''
    y = SRT.forecastFunction(theta, x)
    return y


def saveY(fileName, y):
    '''
    保存结果
    '''
    f = open(fileName, "w")
    m = np.shape(y)[0]
    k = np.shape(y)[1]
    for i in range(m):
        for j in range(k):
            f.write(str(y[i, j]))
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
        d = {'model_str': model_str}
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


def adversarial_samples(dataset):
    x_test, y_test = None, None
    external_dataset_path = './datasets/'
    if dataset == 'mnist':
        x_test = np.load(external_dataset_path + 'mnist_X_adversarial.npy')
        y_test = np.load(external_dataset_path + 'mnist_y_adversarial.npy')
    elif dataset == 'cifar10':
        x_test = np.load(external_dataset_path + 'cifar10_X_adversarial.npy')
        y_test = np.load(external_dataset_path + 'cifar10_y_adversarial.npy')
    elif dataset == 'fashion_mnist':
        x_test = np.load(external_dataset_path + 'fashion_mnist_X_adversarial.npy')
        y_test = np.load(external_dataset_path + 'fashion_mnist_y_adversarial.npy')
    elif dataset == 'svhn':
        x_test = np.load(external_dataset_path + 'svhn_X_adversarial.npy')
        y_test = np.load(external_dataset_path + 'svhn_y_adversarial.npy')
    elif dataset == 'svhn':
        x_test = np.load(external_dataset_path + 'stl10_X_adversarial.npy')
        y_test = np.load(external_dataset_path + 'stl10_y_adversarial.npy')
        # print(x_test)
    return x_test, y_test
