import ctypes
import numpy as np
from numpy.ctypeslib import ndpointer
import os  # 添加这一行
import platform

# 获取当前文件所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))

# 根据操作系统选择正确的库文件扩展名
if platform.system() == 'Windows':
    lib_name = "lib.dll"
else:
    lib_name = "lib.so"

lib_path = os.path.join(current_dir, lib_name)

lib = ctypes.cdll.LoadLibrary(lib_path)
fun = lib.ig
fun.restype = None
fun.argtypes = [ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                ctypes.c_int,
                ndpointer(ctypes.c_double, flags="C_CONTIGUOUS")]


def matrix_information_gain(matrix):
    if matrix.dtype != 'float64':
        matrix = matrix.astype(np.dtype('float64'))
    out = np.empty((matrix.shape[0]))
    fun(matrix, matrix.shape[0], matrix.shape[2], out)
    return out