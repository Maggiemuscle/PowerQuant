# -*- coding: utf-8 -*-
"""
通用工具：导入数字开头的模块
"""
import sys
import os
import importlib.util


def import_module(file_name):
    """从当前目录导入数字开头的py文件作为模块"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, file_name)
    module_name = file_name.replace('.py', '').replace(' ', '_')
    
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
