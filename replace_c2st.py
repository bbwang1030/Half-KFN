import os
import numpy as np
import sys

datset = sys.argv[1]
test_type = sys.argv[3]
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
        'large_gn_shift_0.1',
        'large_gn_shift_0.05',
        'large_gn_shift_0.01'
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
        # 'large_img_shift_0',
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
    # 导入模型
    theta222 = loadModel("modelData")
    n222 = np.shape(theta222)[1]
    # 导入数据
    x1 = loadDatatrain("testData")[0]
    y = loadDatatrain("testData")[1]
    # 预测结果
    y1 = predict(x1, theta222)
    # 保存结果
    saveY("predicttest", y1)
    # 导入数据
    x2 = loadDatatrain("trainData")[0]
    print(x2)
    # 预测结果
    y2 = predict(x2, theta222)
    # 保存结果
    saveY("predicttrain", y2)
    x___ = loadDatatrain_no1("testData")[0]  # 去1
    # print(x3)
    # x4 = loadDatatrain_have1(x3) #加1
# -------------------------------------------------
# PIPELINE START
# -------------------------------------------------
# Define results path and create directory.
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

re=20
k=1
# -------------------------------------------------
# 配置参数
# -------------------------------------------------
# 替换为你实际的实验主目录 (到具体的 shift 文件夹层级)
for shift_idx, shift in enumerate(shifts):
    # old_base_path = "paper_results/multiv/results_selection/results_selection/mnist_large_gn_shift/large_gn_shift_0.05_M20k1"
    old_base_path = path1 + shift + '_M' + str(re) + 'k' + str(k) + '/'
    # 你刚刚跑完 C2ST-NN (1列) 所在的目录，也是最终合并结果的保存目录 (目标文件)
    # shift_path = "./paper_results/multiv/mnist_large_gn_shift/large_gn_shift_0.05_M20k1"

    new_base_path = path + shift + '_M' + str(re) + 'k' + str(k) + '/'
    # shift_path = "./paper_results/multiv/mnist_large_gn_shift/large_gn_shift_0.05_M20k1"
    run_folders = range(100)

    # C2ST-NN 在你原来 14 个方法中的列索引 (0-indexed)
    # 按照你之前的 baselines 列表: ["MMD", "FR", "Energy", "C2ST-NN", ...]，它应该是第 4 个，所以索引是 3
    c2st_idx = 3
    sign_level = 0.05

    all_p_vals = []
    all_times = []

    # 需要处理的三个核心聚合表
    filenames = ["mean_p_vals.csv", "std_p_vals.csv", "mean_power_vals.csv"]

    # C2ST-NN 在你原来 14 个方法中的列索引 (0-indexed)
    # 顺序: MMD(0), FR(1), Energy(2), C2ST-NN(3), ...

    # -------------------------------------------------
    # 2. 执行替换与缝合
    # -------------------------------------------------
    print("开始合并 14 列完整数据表...")

    for fname in filenames:
        old_file = os.path.join(old_base_path, fname)
        new_file = os.path.join(new_base_path, fname)

        # 检查文件是否存在
        if not os.path.exists(old_file):
            print(f"❌ 错误: 找不到 14 列源文件: {old_file}")
            continue
        if not os.path.exists(new_file):
            print(f"❌ 错误: 找不到新生成的 1 列文件: {new_file}")
            continue

        # 加载数据
        data_14 = np.loadtxt(old_file, delimiter=",")
        data_1_c2st = np.loadtxt(new_file, delimiter=",")

        print(f"正在处理 {fname}:")
        print(f"  -> 从源库加载底表: {data_14.shape}")
        print(f"  -> 从本地加载新列: {data_1_c2st.shape}")

        # 鲁棒性处理：确保 data_1_c2st 是 1D 数组或 (N, 1) 的 2D 数组
        if data_1_c2st.ndim > 1:
            # 如果是 (N, 14) 这种意外情况（比如你之前误操作了），取第一列
            # 如果是 (N, 1)，也取第一列
            actual_c2st_column = data_1_c2st[:, 0]
        else:
            actual_c2st_column = data_1_c2st

        # 执行替换操作
        try:
            data_14[:, c2st_idx] = actual_c2st_column

            # 将合并后的 14 列数据写回到 new_base_path (覆盖掉原来的 1 列文件)
            np.savetxt(new_file, data_14, delimiter=",")
            print(f"  ✅ 成功！已将完整的 14 列数据保存至: {new_file}")

        except ValueError as e:
            print(f"❌ 替换失败: 维度不匹配。请确认样本数量(行数)是否一致。")
            print(f"   具体错误: {e}")

    print("\n所有聚合表替换完毕！现在的 ./ 目录下已经是完整的 14 列数据了。")