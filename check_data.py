import pandas as pd

# 读取训练数据
train_data = pd.read_csv('Train.csv')
print('训练集形状:', train_data.shape)
print('特征列:', train_data.columns.tolist())
print('数据类型:', train_data.dtypes)

# 查看前几行数据
print('\n训练集前5行:')
print(train_data.head())

# 读取测试数据
test_data = pd.read_csv('Test.csv')
print('\n测试集形状:', test_data.shape)
print('测试集前5行:')
print(test_data.head())