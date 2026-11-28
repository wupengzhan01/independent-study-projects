"""Observation channels, candidate selection, coverage planning and grid diagnostics."""

import numpy as np
import pickle
import os
import time
import random
import math
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib import rcParams
# from skimage.draw import line
from scipy.spatial import cKDTree

# 设置全局字体为 SimHei（黑体），支持中文
# rcParams['font.sans-serif'] = ['SimHei']  
# rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import itertools

from collections import defaultdict
from scipy import stats  # 用于计算众数
import heapq
from collections import defaultdict

class MyMap:
    # 内置变量
    DEFAULT_WIDTH = 101
    DEFAULT_HEIGHT = 101
    all_dis=2
    # 三类地图
    # 一个是整体的资源地图
    # 一个是探索过的地图，既目标检测，或者局部搜索期间路过的，进行标识
    # 一个是纯记录当前的，每隔一段时间刷新，或者处理完成了就设置为0，主打方便搜索或者预测下一个候选点
    # 造成两个模式，一个是依据整体资源地图，一个是依据当前记录
    # 准则一，先看搜索空白位置，再当前记录，再看整体资源图
    # 探索模式 记录时间---大于设定时间则认为地图刷新，然后重置探索时间
    # 记录模式 记录时间？---有值就认为可以去？还是记录真值？
    # 假如探索模式下，外部检测，检测模式的值，假设可模糊范围是2。
    # 定义文件名作为类的默认属性
    # 探索模式，需要添加不能到达的边界
    ## v0表示基本范围模式
    wide_search=False ## 扩展范围模式 fals--表示基本范围
    offsets = []
    offsets_n = 2
    MAPPRIMARY_CHANNELS = 5  # 主类观测矩阵通道数
    MAPSECONDARY_CHANNELS = 5  # 次类观测矩阵通道数
    primaryTar=[]  ## 目前
    secondaryTar=[]
    PrimaryTarList=[]
    SecondaryTarList=[]
    PrimaryTarListQick=[]
    SecondaryTarListQick=[]
    primaryTarGl=[]  ## 全局
    secondaryTarGL=[]
    primaryextra=[]   ## 额外的，适合扩展范围扫描
    secondaryextra=[]   ## 额外的，适合扩展范围扫描
    primary_raodmap=None
    secondary_raodmap=None
    or_dis=0
    Map_point=None
    Map_AllNum=0
    vist_maxtrix=None
    DisplayFlag=False  ## 地图展示
    vistpercent=0
    Unvisit_Zone_Fix=[]
    scan_count_Ok=50
    Map_AllNum_primary=0   ## 主类观测可走格子数量统计，初始为 0
    Map_AllNum_secondary=0   ## 次类观测可走格子数量统计，初始为 0
    ReNewMapTime=0
    def __init__(self,wide_search=None,DisplayFlag=False, dataset_id=0):
        # 如果外部传入了 wide_search，则更新当前实例的扩展范围模式标志
        # wide_search: bool, True 表示扩展范围模式，False 表示基本范围模式
        if wide_search is not None:
            self.wide_search = wide_search

        # dataset_id: int, 数据集编号或序号，用于生成不同数据集/地图对应的文件
        self.dataset_id = dataset_id
        ## 获取照片
        self._generate_filenames()
        
        # ----------------- 尝试加载已有数据 -----------------
        # load_existing_data() 会尝试从文件加载已有的地图和矩阵数据
        # 如果返回 False，说明没有现有数据，需要初始化全新矩阵
        if not self.load_existing_data():
            # 初始化各类矩阵，包括主类观测矩阵、次类观测矩阵、出现时间、路程时间等
            self._init_matrices()
    
        self.scan_count_visT_primary = np.zeros((self.height, self.width))
        self.scan_count_visT_secondary = np.zeros((self.height, self.width))

        # 初始化访问矩阵模板
        self._init_visit_matrix()
        ## 重置主类观测地图参数
        self.resetmapprimary_matrix()
        ## 生成扫描offset，可能不需要了
        self.generate_offsets()
        ## 地图参数初始化
        self.roadmapCreat()

        ## 画图功能
        self.DisplayFlag= DisplayFlag
        if self.DisplayFlag:
            self.init_display()

        ## 初始化大视角和小视角的 dx, dy 范围
        self._init_view_ranges()

        ## 设置参数主类观测visit参数
        self.make_center_true_matrix()
        ## updatematrix

        # old_shape = self.mapsecondary_matrix.shape  # (height, width, old_channels)
        # new_channels = 5  # 新的通道数，比如增加 scan_count

        # if old_shape[2] < new_channels:
        #     # 创建新的矩阵
        #     new_matrix = np.zeros((self.height, self.width, new_channels), dtype=int)
            
        #     # 复制原来的数据
        #     new_matrix[:, :, :old_shape[2]] = self.mapsecondary_matrix
            
        #     # 替换为新的矩阵
        #     self.mapsecondary_matrix = new_matrix

    def _init_view_ranges(self):
        """
        初始化大视角和小视角的 dx, dy 范围
        """
        # 大视角
        viewnum_x_big, viewnum_y_big = 6, 6  ## 全视角是6，目前大视角模式下，可以认为全部主类观测探测完全
        self.dx_range_big = self._generate_range(viewnum_x_big)
        self.dy_range_big = self._generate_range(viewnum_y_big)

        # 小视角
        viewnum_x_small, viewnum_y_small = 10, 6
         #全视角是10, 6，目前小视角模式下，只认为中间部分的探测是正常的，边缘探测有缺陷，但此时大小范围一样，很怪
        self.dx_range_small = self._generate_range(viewnum_x_small)
        self.dy_range_small = self._generate_range(viewnum_y_small)
    def _init_visit_matrix(self):
        """初始化访问矩阵及模板"""
        # ------------------- 初始化访问矩阵及模板 -------------------
        # vist_maxtrix: 实时访问状态矩阵
        #     False → 未访问/未探索（当前可走）
        #     True  → 已访问/已探索（已走过或不需要再访问）
        self.vist_maxtrix = np.zeros((self.height, self.width), dtype=bool)

        # vist_maxtrix_Or: 原始访问模板/不可走区域模板
        #     False → 未访问/未探索（默认可走）
        #     True  → 已访问/不可走（如障碍、排除区、边界外等）
        self.vist_maxtrix_Or = np.zeros((self.height, self.width), dtype=bool)

    def _generate_filenames(self):
        """根据模式和 dataset_id 生成文件路径"""
        if self.wide_search:  # 扩展范围模式
            suffix = f"_{self.dataset_id}"
        else:  # 基本范围模式
            suffix = f"_{self.dataset_id}_v0"

        self.mapprimary_filename = f'./data/mapprimary_matrix{suffix}.npy'
        self.mapsecondary_filename = f'./data/mapsecondary_matrix{suffix}.npy'
        self.walktime_filename = f'./data/walktime_matrix{suffix}.npy'
        self.occurrence_times_filename = f'./data/occurrence_times{suffix}.pkl'
    
    def _init_matrices(self):
        """初始化各类矩阵（新数据情况）"""
        self.width = MyMap.DEFAULT_WIDTH
        self.height = MyMap.DEFAULT_HEIGHT
        # ----------------- 主类观测矩阵 -----------------
        # shape: (height, width, 5)
        # 通道说明：
        # 0 -> 主类观测整体出现过（ever_seen）
        # 1 -> 探索过（explored）
        # 2 -> 当前存在（current_exist）
        # 3 -> 访问时间 / 不可达标记（visit_time / inaccessible）
        # 4 -> scan_count（扫描次数，用于动态收敛）
        self.mapprimary_matrix = np.zeros((self.height, self.width, MyMap.MAPPRIMARY_CHANNELS), dtype=int)
        # ----------------- 次类观测矩阵 -----------------
        # shape: (height, width, 4)
        # 通道说明：
        # 0 -> 次类观测整体出现过（ever_seen）
        # 1 -> 探索过（explored）
        # 2 -> 当前存在（current_exist）
        # 3 -> 访问时间 / 不可达标记（visit_time / inaccessible）
        self.mapsecondary_matrix = np.zeros((self.height, self.width, MyMap.MAPSECONDARY_CHANNELS), dtype=int)

        self.occurrence_times = [[] for _ in range(self.height * self.width)]
        self.walktime_matrix = np.zeros((self.height, self.width))

        ###  or
        # self.width = MyMap.DEFAULT_WIDTH    # 使用内置变量
        # self.height = MyMap.DEFAULT_HEIGHT   # 使用内置变量
        # self.mapprimary_matrix = np.zeros((self.height, self.width,5), dtype=int)  
        # ## 主类观测地图 三维，0--整体，1--探索过的，2-当前存在记录，3-访问时间 4 -> scan_count （扫描次数）
        # self.mapsecondary_matrix = np.zeros((self.height, self.width,4), dtype=int)  
        # #  次类观测地图 整体，0--整体，1--探索过的，2-当前存在记录，3-访问时间
        # self.occurrence_times = [[] for _ in range(self.height * self.width)]  
        # # 主类观测出现 存储出现时间的列表
        # self.walktime_matrix = np.zeros((self.height, self.width))             # 路程时间矩阵

    def _generate_range(self, viewnum):
        half = viewnum // 2
        if viewnum % 2 == 0:
            return np.arange(-half, half)
        else:
            return np.arange(-half, half + 1)
    def add_unvisit_zone_fix(self, x1: int, y1: int, x2: int, y2: int):
        """
        将矩形 (x1, y1, x2, y2) 添加到 Unvisit_Zone_Fix，并保证坐标顺序正确。
        """
        # 重排坐标，保证 x_min <= x_max, y_min <= y_max
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)


        # 添加矩形
        self.Unvisit_Zone_Fix.append((x_min, y_min, x_max, y_max))
    def set_wide_search(self,inF):
        self.wide_search=inF
    def generate_offsets(self):
        ## 点的范围，这里是正负2
        n=self.offsets_n
        self.offsets=[]
        for x in range(-n, n + 1):  # 从 -n 到 n
            for y in range(-n, n + 1):  # 从 -n 到 n
                self.offsets.append((x, y))

    def get_index(self, x, y):
        x,y=int(x),int(y)
        index_x = x + (self.width // 2)  # 横坐标偏移
        index_y = (self.height // 2) + y  # 
        return index_y, index_x
    def get_coordinates(self, index_y, index_x):
        # 计算 x 和 y 坐标
        y = index_y-(self.height // 2)   # 
        x = index_x - (self.width // 2)    # 横坐标偏移
        
        return int(x), int(y)
    def mark_resource(self, x, y, matrix_type='primary',in2=1):
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            if matrix_type == 'primary':
                self.mapprimary_matrix[index_y, index_x, 0] += in2
                self.mapprimary_matrix[index_y, index_x, 4] = self.scan_count_Ok*2  ## 出现则认为扫描足够了
            elif matrix_type == 'secondary':
                self.mapsecondary_matrix[index_y, index_x, 0] += in2
            else:
                print("无效的矩阵类型")
        else:
            print(f"坐标 ({x}, {y}) 超出范围")

    def is_unvisited_fix(self, x: int, y: int) -> bool:
        """
        判断坐标 (x, y) 是否在未访问区域 Unvisit_Zone_Fix 内。
        """


        # 遍历所有未访问区域
        for x1, y1, x2, y2 in self.Unvisit_Zone_Fix:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return True
        return False


    def mark_resource_zone(self, *args, matrix_type='both'):
        """
        标记资源区域。
        
        支持两种模式：
        1️⃣ mark_resource_zone(x, y)
            根据 (x, y) 所在象限，自动标记到最近边界的矩形区域为 -1。
        2️⃣ mark_resource_zone(x1, y1, x2, y2)
            直接标记 (x1, y1) → (x2, y2) 矩形范围为 -1。

        参数：
            matrix_type: 'primary' | 'secondary' | 'both'，控制标记的矩阵类型。
        """
        if len(args) not in (2, 4):
            print("❌ 参数数量错误，应输入 (x, y) 或 (x1, y1, x2, y2)")
            return

        ymax, xmax, _ = self.mapprimary_matrix.shape

        # ✅ 模式一：输入单点 (x, y)
        if len(args) == 2:
            x, y = args
            index_y, index_x = self.get_index(x, y)
            mid_x, mid_y = self.width // 2, self.height // 2

            # 根据象限确定边界目标点
            if x < 0 and y < 0:      # 左上
                x2, y2 = 0, 0
            elif x >= 0 and y < 0:   # 右上
                x2, y2 = self.width  - 1, 0
            elif x < 0 and y >= 0:   # 左下
                x2, y2 = 0, self.height  - 1
            else:                    # 右下
                x2, y2 = self.width  - 1, self.height  - 1
            x2, y2 =self.get_coordinates(y2,x2)
            x1, y1 = x, y

        # ✅ 模式二：输入矩形 (x1, y1, x2, y2)
        else:
            x1, y1, x2, y2 = args


        self.add_unvisit_zone_fix(x1, y1, x2, y2)

        # 转为索引
        # 转换成矩阵索引
        i1,j1= self.get_index(x1, y1)
        i2,j2 = self.get_index(x2, y2)

        # 确保索引范围正确
        i_min, i_max = min(i1, i2), max(i1, i2)
        j_min, j_max = min(j1, j2), max(j1, j2)

        # 修改矩阵
        self.mapprimary_matrix[i_min:i_max+1, j_min:j_max+1, 3] = -1
        self.mapprimary_matrix[i_min:i_max+1, j_min:j_max+1, 0] = 0
        self.mapsecondary_matrix[i_min:i_max+1, j_min:j_max+1, 3] = -1
        self.vist_maxtrix_Or[i_min:i_max+1, j_min:j_max+1] = True   ## 强制设置为已经去过，（实际上都是不用去的地方，排除区、边界外等）
        self.mapprimary_matrix[i_min:i_max+1, j_min:j_max+1, 4] = self.scan_count_Ok*2   ## 不可到达的地方，直接认为扫描次数足够
    
    def get_matrices(self, matrix_type, copy=False):
        """
        根据 matrix_type 返回 access_matrix, map_matrix

        注意：
        - 默认返回的是原矩阵的 **视图 (view)**，对 access_matrix 或 map_matrix
        做原地修改会直接影响 self.map{matrix_type}_matrix。
        - 如果不希望影响全局矩阵，可以传 copy=True，返回独立副本。
        """
        matrix = getattr(self, f"map{matrix_type}_matrix")

        if copy:
            access_matrix = matrix[:, :, 3].copy()
            map_matrix    = matrix[:, :, 0].copy()
        else:
            access_matrix = matrix[:, :, 3]  # ⚠️ view，原地修改会改到全局
            map_matrix    = matrix[:, :, 0]  # ⚠️ 同上
        # # 读取用，不修改
        # access_matrix, map_matrix = self.get_matrices("primary")

        # # 想要修改但不影响全局
        # access_matrix, map_matrix = self.get_matrices("primary", copy=True)
        return access_matrix, map_matrix
    def getExistTar(self,matrix_type='primary'):
        if matrix_type == 'primary':
            tarmatrix=self.mapprimary_matrix.copy()
        elif matrix_type == 'secondary':
            tarmatrix=self.mapsecondary_matrix.copy()
        nonzero_indices = np.nonzero(tarmatrix[:, :, 2])
        coordinates_list = []
        if len(nonzero_indices[0]) > 0:
            # 遍历所有非零点，调用get_coordinates并保存结果
            for y, x in zip(nonzero_indices[0], nonzero_indices[1]):
                coord_result = self.get_coordinates(y, x)
                coordinates_list.append(coord_result)
        return coordinates_list
    def update_record_matrix(self, x, y, matrix_type='primary',OkF=True):
        # OkF--True 有 1
        # False -- 没有 0
        """
        更新记录矩阵第2层的状态（是否存在记录）
        x, y: 实际坐标（会转换为矩阵索引）
        matrix_type: 'primary' 表示主类观测，'secondary' 表示次类观测
        OkF: True 表示有记录，False 表示无记录
        """
        OkF1=int(OkF)

        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            if matrix_type == 'primary':
                self.mapprimary_matrix[index_y, index_x, 2] = OkF1
                # self.accessprimary_record_matrix[index_y][index_x] = OkF
            elif matrix_type == 'secondary':
                self.mapsecondary_matrix[index_y, index_x, 2] = OkF1
                # self.accesssecondary_record_matrix[index_y][index_x] = OkF  
            else:
                print("无效的矩阵类型")
        else:
            print(f"坐标 ({x}, {y}) 超出范围")


    def record_time(self, x, y, t):
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            self.occurrence_times[index_y * self.width + index_x].append(t)  # 在对应位置追加时间
        else:
            print(f"坐标 ({x}, {y}) 超出范围")
    
    
    def record_walktime(self, x, y, t_lucheng):
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            # 路程时间的处理
            if self.walktime_matrix[index_y][index_x] == 0:
                self.walktime_matrix[index_y][index_x] = t_lucheng  # 初始设定
            else:
                # 计算新的平均值
                current_value = self.walktime_matrix[index_y][index_x]
                new_average = (current_value + t_lucheng) / 2  # 取平均值
                self.walktime_matrix[index_y][index_x] = new_average  # 更新路程时间矩阵
        else:
            print(f"坐标 ({x}, {y}) 超出范围")
    
    def update_access_matrix_matrix(self, current_time, threshold=8*60):
        primary_access_time = self.mapprimary_matrix[:, :, 3]
        time_check_primary = current_time - primary_access_time
        ## primary_access_time != -1 --无法到达的区域
        primary_access_time[(time_check_primary > threshold) & (primary_access_time != -1)] = 0

        secondary_access_time = self.mapsecondary_matrix[:, :, 3]
        time_check_secondary = current_time - secondary_access_time
        secondary_access_time[(time_check_secondary > threshold) & (secondary_access_time != -1)] = 0
    def resetmapprimary_matrix(self):
        self.mapprimary_matrix[:, :, 3][self.mapprimary_matrix[:, :, 3] != -1] = 0    ## 访问时间重置
        self.vist_maxtrix = self.vist_maxtrix_Or.copy()     ## 全部重置
        self.vistpercent=0
    def getvist_percent(self,UpdateF=False):
        if self.Map_AllNum!=0:
            true_count = np.count_nonzero(self.vist_maxtrix)
            ratio = true_count / self.Map_AllNum
            ratio = float(f"{ratio:.3g}")  # 保留3位有效数字
            if UpdateF:
                self.vistpercent=ratio
            return ratio
        return 0
    


    def record_access_matrix_time(self, x, y, t, matrix_type='primary',viewF=False):
        index_y, index_x = self.get_index(x, y)
        t = int(t)

        # 根据 viewF 选择 dx/dy
        if viewF:
            dx_range = self.dx_range_big
            dy_range = self.dy_range_big
        else:
            dx_range = self.dx_range_small
            dy_range = self.dy_range_small

        for dx in dx_range:
            for dy in dy_range:
        # for dy, dx in offsets:
                new_y = index_y + dy
                new_x = index_x + dx
                
                if 0 <= new_y < self.height and 0 <= new_x < self.width:
                    self.vist_maxtrix[new_y, new_x]=True
                    if matrix_type == 'primary':
                        if self.mapprimary_matrix[new_y, new_x, 3] != -1:
                            ## 扫描
                            if t>self.scan_count_visT_primary[new_y, new_x]+6*10:
                                self.scan_count_visT_primary[new_y, new_x]=t
                                if self.mapprimary_matrix[new_y, new_x, 4]<self.scan_count_Ok+10 :
                                    self.mapprimary_matrix[new_y, new_x, 4] += 1
                            self.mapprimary_matrix[new_y, new_x, 3] = t
                            
                            
                        # self.mapprimary_matrix[new_y, new_x, 3] = t  # 直接赋值第4层访问时间
                    elif matrix_type == 'secondary':
                        if self.mapsecondary_matrix[new_y, new_x, 3] != -1:
                            if t>self.scan_count_visT_secondary[new_y, new_x]+6*10:
                                self.scan_count_visT_secondary[new_y, new_x]=t
                                if self.mapsecondary_matrix[new_y, new_x, 4]<self.scan_count_Ok+10 :
                                    self.mapsecondary_matrix[new_y, new_x, 4] += 1
                            self.mapsecondary_matrix[new_y, new_x, 3] = t
                            
        if self.DisplayFlag:
            self.refresh_display()

    def setscancount(self, x, y, t, matrix_type='primary',viewF=False):
        index_y, index_x = self.get_index(x, y)
        t = int(t)

        # 根据 viewF 选择 dx/dy
        if viewF:
            dx_range = self.dx_range_big
            dy_range = self.dy_range_big
        else:
            dx_range = self.dx_range_small
            dy_range = self.dy_range_small

        for dx in dx_range:
            for dy in dy_range:
        # for dy, dx in offsets:
                new_y = index_y + dy
                new_x = index_x + dx
                
                if 0 <= new_y < self.height and 0 <= new_x < self.width:
                    self.vist_maxtrix[new_y, new_x]=True
                    if matrix_type == 'primary':
                            ## 扫描

                        self.mapprimary_matrix[new_y, new_x, 4] = 2*self.scan_count_Ok
                            
                            
                        # self.mapprimary_matrix[new_y, new_x, 3] = t  # 直接赋值第4层访问时间
                    elif matrix_type == 'secondary':
                        self.mapsecondary_matrix[new_y, new_x, 4] = 2*self.scan_count_Ok
                

    def record_access_matrix_timev0(self, x, y, t, matrix_type='primary',viewF=False):
        ## 原始
        index_y, index_x = self.get_index(x, y)
        # viewF  ---True  ##大视角
        #         ---False  ##小视角
        if viewF:
            viewnum=6
        else:
            viewnum=10
        t = int(t)
        half = viewnum // 2

        # 定义相对位置，包括中心点和周围
        offsets =self.offsets
        for dx in np.arange(-half, half + 1):
            for dy in np.arange(-half, half + 1):
        # for dy, dx in offsets:
                new_y = index_y + dy
                new_x = index_x + dx
                
                if 0 <= new_y < self.height and 0 <= new_x < self.width:
                    if matrix_type == 'primary':
                        if self.mapprimary_matrix[new_y, new_x, 3] != -1:
                            self.mapprimary_matrix[new_y, new_x, 3] = t
                            self.vist_maxtrix[new_y, new_x]=True
                        # self.mapprimary_matrix[new_y, new_x, 3] = t  # 直接赋值第4层访问时间
                    elif matrix_type == 'secondary':
                        if self.mapsecondary_matrix[new_y, new_x, 3] != -1:
                            self.mapsecondary_matrix[new_y, new_x, 3] = t
        if self.DisplayFlag:
            self.refresh_display()
    
    
    def setor_dis(self, tarx, tary, inx, iny):
        self.or_dis = math.sqrt((tarx - inx) ** 2 + (tary - iny) ** 2)*1.5

    def init_display(self):
        plt.ion()

        mat = self.mapprimary_matrix[:, :, 3]

        colors = ['black', 'lightgray', 'blue']  # -1, 0, >0
        cmap = ListedColormap(colors)

        # 边界：长度 = 颜色数 +1
        bounds = [-1.5, -0.5, 0.5, mat.max() + 1]
        norm = BoundaryNorm(bounds, cmap.N)

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10,5))

        # 左图：分类显示三种情况
        self.im1 = self.ax1.imshow(mat, cmap=cmap, norm=norm)
        self.ax1.set_title("mapprimary_matrix[:,:,3] categorical")

        # 右图：vist_maxtrix
        self.im2 = self.ax2.imshow(self.vist_maxtrix, cmap='gray', vmin=0, vmax=1)
        self.ax2.set_title("vist_maxtrix")

        plt.tight_layout()
        plt.show()

        self.cmap1 = cmap
        self.norm1 = norm
        plt.pause(0.01)

    def refresh_display(self):
        mat = self.mapprimary_matrix[:, :, 3]

        self.im1.set_data(mat)
        self.im2.set_data(self.vist_maxtrix)

        self.im1.set_cmap(self.cmap1)
        self.im1.set_norm(self.norm1)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)
    @staticmethod
    def normalize_angle(angle):
        """将角度标准化到 [0, 2π) 区间"""
        return angle % (2 * math.pi)

    @staticmethod
    def angle_diff_circular(a1, a2):
        """计算 a1 和 a2 的最小角差（单位：弧度）"""
        a1 = MyMap.normalize_angle(a1)
        a2 = MyMap.normalize_angle(a2)
        diff = abs(a1 - a2)
        return min(diff, 2 * math.pi - diff)

    def smooth_path_by_direction(self, path, angle_threshold_deg=100):
        if len(path) < 3:
            return path

        angle_threshold_rad = math.radians(angle_threshold_deg)
        new_path = [path[0]]

        # 初始方向
        x0, y0 = path[0]
        x1, y1 = path[1]
        prev_angle = math.atan2(y1 - y0, x1 - x0)

        for i in range(1, len(path) - 1):
            x_curr, y_curr = path[i]
            x_next, y_next = path[i + 1]
            dx_next, dy_next = x_next - x_curr, y_next - y_curr

            # 防止除0
            if dx_next == 0 and dy_next == 0:
                continue

            curr_angle = math.atan2(dy_next, dx_next)
            diff = self.angle_diff_circular(prev_angle, curr_angle)

            if diff < angle_threshold_rad:
                new_path.append((x_curr, y_curr))
                prev_angle = curr_angle

        new_path.append(path[-1])
        return new_path

    def greedy_step_path_v3(self, raodmap, start, goal):

        height, width = raodmap.shape
        sy, sx = start
        gy, gx = goal
        math.hypot(gx - sx, gy - sy)
        if math.hypot(gx - sx, gy - sy)<20:
            return [] 
        ## ok version
        dis1=random.randint(3,6)
        dis2=dis1+random.randint(10,17)  #5,7  2,4
        # ## ok version 1
        # dis1=random.randint(3,7)
        # dis2=dis1+random.randint(5,7)  #5,7  2,4
        # dis1=random.randint(2,3)
        # dis2=dis1+random.randint(2,3)        ## 目标是27，13时候，会来回动，不太行
        max_steps=random.randint(30,55)
        # ✅ 限制搜索区域为包含起点终点的最小矩形
        row_min = max(0, min(sy, gy) - dis2)
        row_max = min(height, max(sy, gy) + dis2 + 1)
        col_min = max(0, min(sx, gx) - dis2)
        col_max = min(width, max(sx, gx) + dis2 + 1)


        sub_raodmap = raodmap[row_min:row_max, col_min:col_max]

        valid_indices = np.argwhere(sub_raodmap == True)
        if valid_indices.size == 0:
            return []  # 没有可通路径

        path = [start]
        current = start
        steps = 0

        while steps < max_steps:
            cy, cx = current
            dist_to_goal = math.sqrt((cy - gy) ** 2 + (cx - gx) ** 2)
            if dist_to_goal <= dis1:
                path.append((gy, gx))
                break

            rel_y = cy - row_min
            rel_x = cx - col_min
            h, w = sub_raodmap.shape
            Y, X = np.ogrid[:h, :w]
            distances = np.sqrt((Y - rel_y) ** 2 + (X - rel_x) ** 2)
            ring_mask = (distances >= dis1) & (distances <= dis2)
            candidates_mask = ring_mask & sub_raodmap

            candidates_indices = np.argwhere(candidates_mask)

            if candidates_indices.size == 0:
                # ✅ 若空心环内没点，从全局 True 中找最近点
                all_true_indices = np.argwhere(sub_raodmap == True)
                if all_true_indices.size == 0:
                    break  # 完全没可通区域

                # 转为全局坐标，并计算离 current 最近的
                global_true_points = [(y + row_min, x + col_min) for y, x in all_true_indices]
                global_true_points.sort(key=lambda p: math.sqrt((p[0] - cy) ** 2 + (p[1] - cx) ** 2))
                next_point = global_true_points[0]
            else:
                candidates_global = [(y + row_min, x + col_min) for y, x in candidates_indices]
                candidates_global.sort(key=lambda p: math.sqrt((p[0] - gy) ** 2 + (p[1] - gx) ** 2))
                next_point = random.choice(candidates_global[:5])

            path.append(next_point)
            current = next_point
            steps += 1
        ## 平滑
        path = self.smooth_path_by_direction(path, angle_threshold_deg=100)
        path = self.smooth_path_by_direction(path, angle_threshold_deg=100)
        return path

    def select_nearby_coordinatev3(self, tarx, tary, inx, iny, matrix_type='primary'):
        if matrix_type == 'primary':
            # access_matrix = self.accessprimary_matrix
            access_matrix = self.mapprimary_matrix[:, :, 3]
            mappoint=self.Map_point
        elif matrix_type == 'secondary':
            access_matrix = self.mapsecondary_matrix[:, :, 3]
            raodmap=self.secondary_raodmap
            # access_matrix = self.accesssecondary_matrix


        sy, sx = self.get_index(inx, iny)
        start = np.array([sy, sx])

        endy,endx = self.get_index(tarx, tary)
        distance = math.sqrt((tarx - inx) ** 2 + (tary - iny) ** 2)
        closeF=distance>10  ## 大于10，优先执行靠近的
        if (mappoint is None or len(mappoint) < 2) :
            return None,None

        if closeF:
            mappoint_array = np.array(mappoint)
            distances = np.linalg.norm(mappoint_array - start, axis=1)
            idx = np.argmin(distances)



            if idx >= len(mappoint) - 1:
                return self.get_coordinates(*mappoint[-1])

            y_curr, x_curr = mappoint[idx]
            y_target, x_target = mappoint[idx + 1]

            # # 2. 获取 P1 和 P2，注意边界
            #     # 防止越界 + 强制“向前走”
            # if idx >= len(mappoint) - 2:
            #     return self.get_coordinates(*mappoint[-1])
            
            # y_curr, x_curr = mappoint[idx + 1]  # ✅ 向前一步作为当前点
            # y_target, x_target = mappoint[idx + 2] if idx + 2 < len(mappoint) else mappoint[-1]
            
            # 沿方向生成中间点
            rand_y = random.randint(min(y_curr, y_target), max(y_curr, y_target))
            rand_x = random.randint(min(x_curr, x_target), max(x_curr, x_target))

            ## 优化
            rand_y, rand_x=self.select_nearby_coordinatev3sub(rand_y,rand_x,endy,endx,matrix_type)

            return self.get_coordinates(rand_y, rand_x)
        else:
            return self.select_nearby_coordinate(tarx, tary, inx, iny, matrix_type)
    
    
    
    def select_nearby_coordinatev3sub(self, current_index_y, current_index_x,target_index_y, target_index_x, matrix_type='primary',search_radius=3):
        self.update_access_matrix_matrix(int(time.time()))
        if matrix_type == 'primary':
            access_matrix = self.mapprimary_matrix[:, :, 3]
            raodmap=self.primary_raodmap.copy()
        elif matrix_type == 'secondary':
            access_matrix = self.mapsecondary_matrix[:, :, 3]
            raodmap=self.secondary_raodmap.copy()
        resy,resx=current_index_y, current_index_x


        # 获取矩阵尺寸
        max_y, max_x = access_matrix.shape
        cy, cx = current_index_y, current_index_x
        ty, tx = target_index_y, target_index_x
        h=search_radius*2
        w=search_radius*2
        # 方向判定

        dy = 1 if ty >= cy else -1
        dx = 1 if tx >= cx else -1

        # 计算起点，根据方向决定起点偏移
        start_y = cy - dy
        start_x = cx - dx

        end_y = start_y + dy * h
        end_x = start_x + dx * w

        # 统一顺序
        y_min = max(0, min(start_y, end_y))
        y_max = min(max_y, max(start_y, end_y))

        x_min = max(0, min(start_x, end_x))
        x_max = min(max_x, max(start_x, end_x))

        # 切片获取子矩阵
        access_submatrix = access_matrix[y_min:y_max, x_min:x_max]
        raodmap_submatrix = raodmap[y_min:y_max, x_min:x_max]
        # 先找 raodmap_submatrix == True 的点（子矩阵内坐标）

        true_indices = np.argwhere(raodmap_submatrix == True)
        if true_indices.size == 0:
            return resy,resx
        # 筛选出这些点对应 access_submatrix 是否为0
        zero_access_mask = (access_submatrix[true_indices[:,0], true_indices[:,1]] == 0)
        zero_access_indices = true_indices[zero_access_mask]

        zero_access_mask = (access_submatrix[true_indices[:, 0], true_indices[:, 1]] == 0)
        zero_access_indices = true_indices[zero_access_mask]

        if zero_access_indices.size > 0:
            # 随机选择一个符合条件的点
            y_sub, x_sub = zero_access_indices[random.randint(0, zero_access_indices.shape[0] - 1)]
            return y_sub + y_min, x_sub + x_min
        else:
            # 随机选择一个 raodmap==True 的点
            y_sub, x_sub = true_indices[random.randint(0, true_indices.shape[0] - 1)]
            return y_sub + y_min, x_sub + x_min
        # # 限制区域范围，避免越界
        # row_min = max(current_index_y - search_radius, 0)
        # row_max = min(current_index_y + search_radius + 1, max_y)
        # col_min = max(current_index_x - search_radius, 0)
        # col_max = min(current_index_x + search_radius + 1, max_x)

        # # 提取局部矩阵
        # access_submatrix = access_matrix[row_min:row_max, col_min:col_max]
        # raodmap_submatrix = raodmap[row_min:row_max, col_min:col_max]

        return resy,resx

    def RaodTarCreat1(self, tarx, tary, inx, iny, matrix_type='primary'):
        ## 获取有主类观测的路径！！
        if matrix_type == 'primary':
            # access_matrix = self.accessprimary_matrix
            access_matrix = self.mapprimary_matrix[:, :, 3]
            raodmap=self.primary_raodmap.copy()
        elif matrix_type == 'secondary':
            access_matrix = self.mapsecondary_matrix[:, :, 3]
            raodmap=self.secondary_raodmap.copy()
            # access_matrix = self.accesssecondary_matrix


        start = self.get_index(inx, iny)
        goal = self.get_index(tarx, tary)
        if raodmap is not None:
            self.Map_point= self.greedy_step_path_v3(raodmap, start, goal)
        # else:
        #     return self.select_nearby_coordinate(tarx, tary, inx, iny, matrix_type)

    def select_nearby_coordinatev2(self, tarx, tary, inx, iny, matrix_type='primary'):

        self.update_access_matrix_matrix(int(time.time()))
        distance = math.sqrt((tarx - inx) ** 2 + (tary - iny) ** 2)
        # if distance<self.or_dis:
        #     orFlag=True
        # else:
        #     orFlag=False
        orFlag=False
        # 获取当前和目标位置的索引
        target_index_y, target_index_x = self.get_index(tarx, tary)
        current_index_y, current_index_x = self.get_index(inx, iny)
        min_y = min(current_index_y, target_index_y)
        max_y = max(current_index_y, target_index_y)
        min_x = min(current_index_x, target_index_x)
        max_x = max(current_index_x, target_index_x)
        candidates_within_target_zone = []
        for search_radius in [3, 7, 9,13]:

            if matrix_type == 'primary':
                # access_matrix = self.accessprimary_matrix
                access_matrix = self.mapprimary_matrix[:, :, 3]
                raodmap=self.primary_raodmap.copy()
            elif matrix_type == 'secondary':
                access_matrix = self.mapsecondary_matrix[:, :, 3]
                raodmap=self.secondary_raodmap.copy()
                # access_matrix = self.accesssecondary_matrix



            # 搜索区域的边界
            row_min = max(current_index_y - search_radius, 0)
            row_max = min(current_index_y + search_radius + 1, access_matrix.shape[0])
            col_min = max(current_index_x - search_radius, 0)
            col_max = min(current_index_x + search_radius + 1, access_matrix.shape[1])

            # 取出 search 区域

            search_area = access_matrix[row_min:row_max, col_min:col_max]

            # 如果 raodmap 存在，添加额外条件
            if raodmap is not None:
                raodmap_area = raodmap[row_min:row_max, col_min:col_max]
                # 条件：access_matrix == 0 且 raodmap == True
                zero_mask = (search_area == 0)
                if np.any(zero_mask):  # 如果有等于0的点
                    combined_mask = zero_mask & (raodmap_area == True)
                else:
                    combined_mask = (raodmap_area == True)
            else:
                # 只用 access_matrix 条件
                combined_mask = (search_area == 0)

            # 使用布尔索引找到所有的零元素
            zero_indices = np.argwhere(combined_mask)
            if zero_indices.size:
                

        # 如果没有找到未访问元素，返回 None 或者其他处理
        # if not zero_indices.size:
        #     print("No unvisited coordinates found in the search area.")
        #     return None, None  # 返回 None 表示未找到


                # # 收集在目标区域内的未访问坐标
                ## 必须不然会出现原地转圈
                candidates_within_target_zone = []

                for index_y, index_x in zero_indices:
                    global_y = index_y + row_min
                    global_x = index_x + col_min
                    if orFlag:
                        in_zone = (min_y <= global_y <= max_y) or (min_x <= global_x <= max_x)
                    else:
                        in_zone = (min_y <= global_y <= max_y) and (min_x <= global_x <= max_x)

                    if in_zone:
                        candidates_within_target_zone.append((global_y, global_x))

                candidates_within_target_zone = [
                    (y, x) for (y, x) in candidates_within_target_zone 
                    if not (y == current_index_y and x == current_index_x)
                ]
                if candidates_within_target_zone:
                    
        # 如果找到了在目标区域内的未访问坐标，则随机选择一个
            # 筛选距离 ≤ 4 的点（欧几里得距离）
                    tardis=7
                    filtered_candidates = [
                        (y, x) for (y, x) in candidates_within_target_zone
                        if ((y - current_index_y) ** 2 + (x - current_index_x) ** 2) ** 0.5 <= tardis
                    ]

                    if filtered_candidates:
                        best_choice = random.choice(filtered_candidates)
                        print('search_radius: '+str(search_radius))
                        return self.get_coordinates(best_choice[0], best_choice[1])

            return None, None  # candidates_within_target_zone 为空时的返回

    def select_nearby_coordinate(self, tarx, tary, inx, iny, matrix_type='primary', search_radius=10):
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            # access_matrix = self.accessprimary_matrix
            access_matrix = self.mapprimary_matrix[:, :, 3]

        elif matrix_type == 'secondary':
            access_matrix = self.mapsecondary_matrix[:, :, 3]
            # access_matrix = self.accesssecondary_matrix

        # 获取当前和目标位置的索引
        target_index_y, target_index_x = self.get_index(tarx, tary)
        current_index_y, current_index_x = self.get_index(inx, iny)

        # 搜索区域的边界
        row_min = max(current_index_y - search_radius, 0)
        row_max = min(current_index_y + search_radius + 1, access_matrix.shape[0])
        col_min = max(current_index_x - search_radius, 0)
        col_max = min(current_index_x + search_radius + 1, access_matrix.shape[1])


        search_area = access_matrix[row_min:row_max, col_min:col_max]

        # 使用布尔索引找到所有的零元素
        zero_indices = np.argwhere(search_area == 0)

        # 如果没有找到未访问元素，返回 None 或者其他处理
        if not zero_indices.size:
            print("No unvisited coordinates found in the search area.")
            return None, None  # 返回 None 表示未找到

        # 收集在目标区域内的未访问坐标
        candidates_within_target_zone = []

        for index_y, index_x in zero_indices:
            global_y = index_y + row_min
            global_x = index_x + col_min
            
            # 判断坐标是否在目标区域内
            if (min(current_index_y, target_index_y) <= global_y < max(current_index_y, target_index_y) + 1 and
                    min(current_index_x, target_index_x) <= global_x < max(current_index_x, target_index_x) + 1):
                candidates_within_target_zone.append((global_y, global_x))

        candidates_within_target_zone = [
            (y, x) for (y, x) in candidates_within_target_zone 
            if not (y == current_index_y and x == current_index_x)
        ]
        # 如果找到了在目标区域内的未访问坐标，则随机选择一个
        if candidates_within_target_zone:
            best_choice = random.choice(candidates_within_target_zone)
            return self.get_coordinates(best_choice[0], best_choice[1])
        else:
            return None, None  # 返回 None 表示未找到

    def record_access_matrix_reset(self,matrix_type='primary'):
        ## 最好加上缩放坐标，还有模糊系数，不然存在部分小点
        if matrix_type == 'primary':
            self.mapprimary_matrix[:, :, 3] = 0
            # self.accessprimary_matrix = np.zeros((self.height, self.width), dtype=float) 
        elif matrix_type == 'secondary':
            self.mapsecondary_matrix[:, :, 3] = 0
            # self.accesssecondary_matrix = np.zeros((self.height, self.width), dtype=float)  # 新增的访问时间矩阵  次类观测


    def load_existing_data(self):
        """检查文件是否存在并加载数据，如果存在的话"""
        if os.environ.get("MAP_ARCHIVE_ENABLE_PERSISTENCE") != "1":
            return False
        try:
            if os.path.exists(self.mapprimary_filename):
                self.mapprimary_matrix = np.load(self.mapprimary_filename)
                self.mapsecondary_matrix = np.load(self.mapsecondary_filename)
                self.walktime_matrix = np.load(self.walktime_filename)

                
                with open(self.occurrence_times_filename, 'rb') as f:
                    self.occurrence_times = pickle.load(f)

                # 根据加载的数据更新 width 和 height
                self.height, self.width = self.mapprimary_matrix.shape[:2]

                
                return True  # 数据加载成功
            else:
                return False  # 文件不存在
        except Exception as e:
            print(f"Error loading data: {e}")
            return False  # 加载失败

    def save_matrices(self):
        """保存当前的矩阵和数据"""
        if os.environ.get("MAP_ARCHIVE_ENABLE_PERSISTENCE") != "1":
            raise RuntimeError("Set MAP_ARCHIVE_ENABLE_PERSISTENCE=1 to enable map storage.")

        np.save(self.mapprimary_filename, self.mapprimary_matrix)
        np.save(self.mapsecondary_filename, self.mapsecondary_matrix)
        np.save(self.walktime_filename, self.walktime_matrix)
        # np.save(self.accessprimary_filename, self.accessprimary_matrix)
        # np.save(self.accesssecondary_filename, self.accesssecondary_matrix)

        # 保存 occurrence_times
        with open(self.occurrence_times_filename, 'wb') as f:
            pickle.dump(self.occurrence_times, f)
    

    def getmered(self,valid_true_indices):
        

        # 计算距离并合并
        merged_indices = []
        visited = set()  # 用于跟踪合并过的点
        
        for i, idx_a in enumerate(valid_true_indices):
            if i in visited:
                continue
            
            merged_group = [idx_a]  # 存储合并的一组索引
            coord_a = self.get_coordinates(idx_a[0], idx_a[1])  # 获取坐标
            
            for j in range(i + 1, len(valid_true_indices)):
                idx_b = valid_true_indices[j]
                coord_b = self.get_coordinates(idx_b[0], idx_b[1])  # 获取坐标
                
                distance = np.sqrt((coord_a[0] - coord_b[0]) ** 2 + (coord_a[1] - coord_b[1]) ** 2)
                
                if distance < 3:
                    merged_group.append(idx_b)
                    visited.add(j)  # 标记为已访问
            
            merged_indices.append(merged_group)
            visited.add(i)  # 标记当前点为已访问

        # 最终得到的 valid_true_indices 只保留每组的第一个索引
        final_valid_true_indices = [list(group[0]) for group in merged_indices]
        return final_valid_true_indices

    def filter_nearby_indices(self,tar,index_x,index_y):
        filtered_tar = []
        ## 注意tar xy储存方式
        if len(tar) > 0:  # 检查是否有值
            for item in tar:
                distance = math.sqrt((item[0] - index_y) ** 2 + (item[1] - index_x) ** 2)
                if distance >= 3:
                    filtered_tar.append(item)
                # else:
                    
                #     print('去除index')
        return filtered_tar

    def cancelTar(self,x, y,matrix_type='primary'):
        index_y, index_x = self.get_index(x, y)
        if matrix_type == 'primary':
            ## 主类观测浏览记录

            Tar1=self.primaryTar
            Tar2=self.primaryTarGl
        elif matrix_type == 'secondary':

            Tar1=self.secondaryTar
            Tar2=self.secondaryTarGL
        Tar1=self.filter_nearby_indices(Tar1,index_x,index_y)
        Tar2=self.filter_nearby_indices(Tar2,index_x,index_y)
        if matrix_type == 'primary':
            self.primaryTar=Tar1
            self.primaryTarGl=Tar2
        elif matrix_type == 'secondary':
            self.secondaryTar=Tar1
            self.secondaryTarGl=Tar2

    def select_coordinate(self,x, y,matrix_type='primary'):
        """根据给定的 (x, y) 和 access_matrix、map_matrix 选择一个坐标"""
        self.update_access_matrix_matrix(int(time.time()))
        index_y, index_x = self.get_index(x, y)
        if matrix_type == 'primary':
            ## 主类观测浏览记录
            access_matrix=self.mapprimary_matrix[:, :, 3]
            ## 全局主类观测
            map_matrix=self.mapprimary_matrix[:, :, 0]
            ## 主类观测记录
            record_matrix=self.mapprimary_matrix[:, :, 2].astype(bool)

            Tar1=self.primaryTar
            Tar2=self.primaryTarGl
        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]
            map_matrix=self.mapsecondary_matrix[:, :, 0]
            record_matrix=self.mapsecondary_matrix[:, :, 2].astype(bool)
            Tar1=self.secondaryTar
            Tar2=self.secondaryTarGL
        # 确保输入坐标是有效的
        # if x < 0 or y < 0 or x >= access_matrix.shape[0] or y >= access_matrix.shape[1]:
        #     raise ValueError("Invalid coordinates (x, y).")

        # 提取零的 access_matrix 的坐标
            ## 提取没访问过区域
        zero_indices = np.argwhere(access_matrix == 0)
        ## 注意返回的的是，row（纵坐标（行索引）），col（横坐标（列索引））
        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            ## 全部访问过，则认为默认用全部坐标都考虑在内
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        # 检查这些可访问位置中是否存在真值
        ## 检测未访问的地方是否标记了有空的主类观测或者待确认的次类观测
        valid_true_indices = zero_indices[record_matrix[zero_indices[:, 0], zero_indices[:, 1]]]

        if len(valid_true_indices) > 0:
            ## 未访问的地方有没有记录过主类观测，有的话，去那里
            print('有真值')
            if len(Tar1)==0:
                Tar1=self.getmered(valid_true_indices)
                
            corsel=random.choice(Tar1)
            # Tar1.remove(corsel)
            ## 更新储存

            finalx,finaly=self.get_coordinates(corsel[0], corsel[1])

        else:
            ## 未完
            ## 没有找到记录过的主类观测，直接按照整体走
            if len(Tar2)==0:
                ## 整体有
                zero_indices1 = np.argwhere(map_matrix != 0)
                if len(zero_indices1)==0:
                    ## 整体都没有
                    ## 修正
                    zero_indices1 = np.argwhere(map_matrix == 0)
                Tar2=self.getmered(zero_indices1)

            corsel=random.choice(Tar2)
            # Tar2.remove(corsel)
            finalx,finaly=self.get_coordinates(corsel[0], corsel[1])

        if matrix_type == 'primary':
            self.primaryTar=Tar1
            self.primaryTarGl=Tar2
        elif matrix_type == 'secondary':
            self.secondaryTar=Tar1
            self.secondaryTarGl=Tar2

        return finalx,finaly

    def select_coordinateeasyQick(self,inx,iny,matrix_type='primary', radius=20,ranmnum=1):
        """
        根据给定的索引和半径，从矩阵中选择符合条件的坐标点。

        Args:
            inx (int): 输入的x坐标索引。
            iny (int): 输入的y坐标索引。
            matrix_type (str, optional): 矩阵类型，可选 'primary' 或 'secondary'。默认为 'primary'。
            radius (int, optional): 搜索半径。默认为 20。
            ranmnum (int, optional): 需要返回的坐标点数量。默认为 1。

        Returns:
            tuple or list: 如果 ranmnum 为 1，返回一个坐标点 (x, y)；否则返回一个坐标点列表。

        Raises:
            ValueError: 如果矩阵类型不是 'primary' 或 'secondary'。
        """
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.mapprimary_matrix[:, :, 3]
            map_matrix=self.mapprimary_matrix[:, :, 0]
        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]
            map_matrix=self.mapsecondary_matrix[:, :, 0]
        zero_indices = np.argwhere(access_matrix == 0)

        ## 查看存在过的
        mask = map_matrix[zero_indices[:, 0], zero_indices[:, 1]] > 0
        valid_true_indices = zero_indices[mask]
        if len(valid_true_indices)>20:
            zero_indices=valid_true_indices
        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        rows = zero_indices[:, 0]
        cols = zero_indices[:, 1]

        center_y, center_x = self.get_index(inx, iny)


        # 计算距离
        dy = zero_indices[:, 0] - center_y
        dx = zero_indices[:, 1] - center_x
        distances = np.sqrt((dx)**2 + (dy)**2)

        # 选出在 radius 范围内的点
        close_indices = zero_indices[distances <= radius]

        candidates = close_indices 
        if len(candidates)==0:
            ## 错误
            return self.get_coordinates(random.randint(-30,30), random.randint(-30,30))
        selected_index = np.random.choice(len(candidates))
        chosen_index_y, chosen_index_x = candidates[selected_index]

        if ranmnum == 1:
            selected_index = np.random.choice(len(candidates))
            chosen_y, chosen_x = candidates[selected_index]
            return self.get_coordinates(chosen_y, chosen_x)
        else:
            num = min(ranmnum, len(candidates))
            selected_indices = random.sample(list(candidates), num)
            return [self.get_coordinates(y, x) for y, x in selected_indices]

        # return self.get_coordinates(chosen_index_y, chosen_index_x)
    

    def select_coordinateeasy(self,matrix_type='primary', radius=30):
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.mapprimary_matrix[:, :, 3]

        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]

        zero_indices = np.argwhere(access_matrix == 0)

        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        rows = zero_indices[:, 0]
        cols = zero_indices[:, 1]

        center_y, center_x = self.get_index(0, 0)


        # 计算距离
        dy = zero_indices[:, 0] - center_y
        dx = zero_indices[:, 1] - center_x
        distances = np.sqrt(dx**2 + dy**2)

        # 选出在 radius 范围内的点
        close_indices = zero_indices[distances <= radius]

        # 如果有近点，用这些；否则用所有 zero_indices
        candidates = close_indices if len(close_indices) > 500 else zero_indices

        selected_index = np.random.choice(len(candidates))
        chosen_index_y, chosen_index_x = candidates[selected_index]


        # ## old version
        # selected_index = np.random.choice(len(zero_indices))
      
        # # 返回选中的坐标（index_y, index_x）
        # chosen_index_y, chosen_index_x = zero_indices[selected_index]

        # 调用 get_coordinates 将其转换回 (x, y)
        return self.get_coordinates(chosen_index_y, chosen_index_x)
    
    
    def select_coordinateeasyv3(self,matrix_type='primary', radius=30):
        ## 依据出现过的选取
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.mapprimary_matrix[:, :, 3]
            roadmap1=self.primary_raodmap.copy()
        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]
            roadmap1=self.secondary_raodmap.copy()
        zero_indices = np.argwhere(roadmap1)

        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(roadmap1.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        rows = zero_indices[:, 0]
        cols = zero_indices[:, 1]

        center_y, center_x = self.get_index(0, 0)


        dy = zero_indices[:, 0] - center_y
        dx = zero_indices[:, 1] - center_x

        # 满足 "x 或 y 相对差值 > radius" 的条件
        mask = (np.abs(dx) > radius) | (np.abs(dy) > radius)
        close_indices = zero_indices[mask]

        # 如果有近点，用这些；否则用所有 zero_indices
        # candidates = close_indices if len(close_indices) > 500 else zero_indices
        candidates=close_indices
        if len(candidates)==0:
            ## 错误
            return self.get_coordinates(random.randint(-30,30), random.randint(-30,30))
        selected_index = np.random.choice(len(candidates))


        chosen_index_y, chosen_index_x = candidates[selected_index]
        if (len(candidates)<40 and random.random()<0.3) or random.random()<0.1:
            
                ## 以防太少
                tary,tarx=random.choice([1,-1])*random.randint(40,50), random.choice([1,-1])*random.randint(40,50)
                chosen_index_y, chosen_index_x = self.get_index(tary,tarx)

        return self.get_coordinates(chosen_index_y, chosen_index_x)
    
    def vistslect(self,window_size=8,min_points=20):
        """
        使用整除分组快速筛选密集区域点

        参数:
            valid_indices: [[y1,x1], [y2,x2], ...] 形状的 numpy 数组
            window_size: 分组块大小（默认 6x6）
            min_points: 每个块中保留点的最小数量

        返回:
            filtered_points: 满足条件的 numpy 数组坐标
        """
        zero_indices = np.argwhere(~self.vist_maxtrix)
        map_matrix=self.mapprimary_matrix[:, :, 0]
        mask = map_matrix[zero_indices[:, 0], zero_indices[:, 1]] > 0
        valid_true_indices = zero_indices[mask]
        block_dict = defaultdict(list)
        tarx,tary=None,None
        if len(valid_true_indices)>30:
            valid_indices=valid_true_indices
            
            
            # 将点按块进行分组
            for y, x in valid_indices:
                block_y, block_x = y // window_size, x // window_size
                block_dict[(block_y, block_x)].append((y, x))

            # 过滤出密集的块
            filtered_points = []
            for points in block_dict.values():
                if len(points) >= min_points:
                    filtered_points.extend(points)
            if len(filtered_points)>20:
                # 随机选取一个点
                print('在附近移动，不好，挑选没去过的')
                print('成功找到tarx,tary')
                selected_index = np.random.choice(len(filtered_points))
                chosen_index_y, chosen_index_x = filtered_points[selected_index]
                tarx,tary=self.get_coordinates(chosen_index_y, chosen_index_x)
                print(tarx,tary)
        return tarx,tary


    def select_target_nearby(self, x, y, matrix_type='primary', scan_mode=False):
        """
        基于当前位置(x,y)选择目标，返回地图索引(index_x, index_y)
        优先级：
            1. 当前存在记录 (map[:,:,2]) 距离随机20~30
            2. 未访问且出现过 (vist_maxtrix=False & map[:,:,3]!=-1) 距离>20
            3. 扫描模式: 未访问 (vist_maxtrix=False)，仅 scan_mode=True 时执行
        """
        index_y, index_x = self.get_index(x, y)

        map_matrix = self.mapprimary_matrix if matrix_type == 'primary' else self.mapsecondary_matrix
        height, width = map_matrix.shape[:2]

        ys, xs = np.indices((height, width))
        dist = np.sqrt((xs - index_x)**2 + (ys - index_y)**2)

        # ----------------- 扫描模式 -----------------
        if scan_mode:
            mask3 = ~self.vist_maxtrix & (map_matrix[:, :, 3] != -1)
            candidates3 = np.argwhere(mask3)
            if candidates3.size > 0:
                idx = np.random.choice(len(candidates3))
                return candidates3[idx, 1], candidates3[idx, 0]  # 返回索引
            else:
                return None, None

        # ----------------- 逻辑1 -----------------
        randdis = random.randint(20, 30)
        mask1 = (map_matrix[:, :, 2] != 0) & (dist >= 20) & (dist <= randdis)
        candidates1 = np.argwhere(mask1)
        if candidates1.size > 0:
            idx = np.random.choice(len(candidates1))
            return candidates1[idx, 1], candidates1[idx, 0]  # 返回索引

        # ----------------- 逻辑2 -----------------
        mask2 = (~self.vist_maxtrix) & (map_matrix[:, :, 3] != -1) & (dist > 20)
        candidates2 = np.argwhere(mask2)
        if candidates2.size > 0:
            idx = np.random.choice(len(candidates2))
            return candidates2[idx, 1], candidates2[idx, 0]  # 返回索引



    def select_coordinateeasyv2(self,matrix_type='primary', radius=30):
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.mapprimary_matrix[:, :, 3]

        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]

        zero_indices = np.argwhere(access_matrix == 0)

        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        rows = zero_indices[:, 0]
        cols = zero_indices[:, 1]

        center_y, center_x = self.get_index(0, 0)


        # 计算距离
        dy = zero_indices[:, 0] - center_y
        dx = zero_indices[:, 1] - center_x
        distances = np.sqrt(dx**2 + dy**2)

        far_indices = zero_indices[distances > radius]

        # 如果没有满足条件的点，就回退为所有 zero_indices
        if len(far_indices) == 0:
            print(f"No entries found with distance > {radius}, falling back to all zero_indices.")
            far_indices = zero_indices

        # 随机选取一个点
        selected_index = np.random.choice(len(far_indices))
        chosen_index_y, chosen_index_x = far_indices[selected_index]
        return self.get_coordinates(chosen_index_y, chosen_index_x)
    

    def showresv1(self):
    # 假设 access_matrix 是一个 2D numpy 数组
        access_matrix = self.mapprimary_matrix[:, :, 0]  # 取出第三个通道的矩阵
        masked_matrix = np.ma.masked_where(access_matrix == 0, access_matrix)

        # 创建 colormap：将0对应为白色，其它使用viridis
        cmap = plt.cm.viridis
        new_cmap = cmap.copy()
        new_cmap.set_bad(color='white')  # 将被mask的部分设置为白色

        plt.figure(figsize=(8, 6))
        plt.imshow(masked_matrix, cmap=new_cmap, interpolation='nearest')
        plt.colorbar(label='Access Value')
        plt.title('Access Matrix (0 in White)')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.show()

    def showresvmap(self):
        access_matrix = self.mapprimary_matrix[:, :, 0]  # 取出第三个通道的矩阵
        masked_matrix = np.ma.masked_where(access_matrix == 0, access_matrix)

        # 创建 colormap：将0对应为白色，其它使用viridis
        cmap = plt.cm.viridis
        new_cmap = cmap.copy()
        new_cmap.set_bad(color='white')  # 将被mask的部分设置为白色

        plt.figure(figsize=(8, 6))
        plt.imshow(masked_matrix, cmap=new_cmap, interpolation='nearest')
        
        # ✅ 如果 self.Map_point 存在，绘制路径
        if hasattr(self, 'Map_point') and self.Map_point:
            map1 = self.Map_point
            # map2 = self.smooth_path_by_direction(map1, angle_threshold_deg=100)
            # map2 = self.smooth_path_by_direction(map2, angle_threshold_deg=100)
            map2 = map1
            # 原始路径（红色）
            y_vals1 = [pt[0] for pt in map1]
            x_vals1 = [pt[1] for pt in map1]
            plt.plot(x_vals1, y_vals1, color='red', linewidth=2, label='Original Path')

            # 平滑路径（橙色）
            y_vals2 = [pt[0] for pt in map2]
            x_vals2 = [pt[1] for pt in map2]
            plt.plot(x_vals2, y_vals2, color='orange', linestyle='--', linewidth=2, label='Smoothed Path')

            # 标注起点和终点（以原始路径为准）
            plt.scatter([x_vals1[0]], [y_vals1[0]], color='green', label='Start')
            plt.scatter([x_vals1[-1]], [y_vals1[-1]], color='blue', label='Goal')

            plt.legend()

        plt.colorbar(label='Access Value')
        plt.title('Access Matrix (0 in White)')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')
        plt.show()


    def generate_roadmap(self, matrix_type='primary', apply_center_mask=False):
        """
        生成主类观测或次类观测可走矩阵，并更新第3通道标记不可走位置。
        
        参数：
            matrix_type: 'primary' 或 'secondary'
            apply_center_mask: 是否对中心区域 ±3 范围做特殊处理（主类观测需要，次类观测不需要）
        """
        if matrix_type == 'primary':
            matrix = self.mapprimary_matrix
            road_map = self.primary_raodmap
        elif matrix_type == 'secondary':
            matrix = self.mapsecondary_matrix
            road_map = self.secondary_raodmap
        else:
            raise ValueError("matrix_type 必须为 'primary' 或 'secondary'")

        # ------------------- 初始化布尔矩阵 -------------------
        if road_map is None:
            road_map = np.ones((self.height, self.width), dtype=bool)
        else:
            # 重置已有矩阵为全 True
            road_map[:, :] = True

        # 同步回类属性
        if matrix_type == 'primary':
            self.primary_raodmap = road_map
        else:
            self.secondary_raodmap = road_map

        # ------------------- 准备访问矩阵 -------------------
        access_matrix = matrix[:, :, 0].copy()  # 历史出现情况
        scan_matrix  = matrix[:, :, 4]          # scan_count 通道（修改会同步到原矩阵）

        # ------------------- 中心区域特殊处理 -------------------
        if apply_center_mask:
            center_y, center_x = self.get_index(0, 0)
            y_start = max(center_y - 3, 0)
            y_end   = min(center_y + 4, self.height)
            x_start = max(center_x - 3, 0)
            x_end   = min(center_x + 4, self.width)
            access_matrix[y_start:y_end, x_start:x_end] = 2

        # ------------------- 更新 scan_count -------------------
        nonzero_mask = access_matrix != 0
        scan_matrix[nonzero_mask] = self.scan_count_Ok * 2

        # ------------------- 标记不可走位置 -------------------
        unseen_high_scan_mask = (access_matrix == 0)   & (scan_matrix > self.scan_count_Ok)
        road_map[unseen_high_scan_mask] = False
        # ------------------- 将未访问区域也标记为不可走 -------------------
        road_map[self.vist_maxtrix_Or] = False  

        matrix[:, :, 3] = 0          # 先将第3通道全设为0

        matrix[:, :, 3][~road_map] = -1  # 第3通道标记不可走

        # ------------------- 统计非零元素 -------------------
        walkable_count = np.count_nonzero(road_map)  # True 表示可走

        # 保存到对应属性
        if matrix_type == 'primary':
            self.Map_AllNum_primary = walkable_count
            self.vist_maxtrix_Or= (~road_map).copy()   ## 取反，不可走的地方，默认走过
        elif matrix_type == 'secondary':
            self.Map_AllNum_secondary = walkable_count


    def roadmapCreatv1(self):
        """
        生成主类观测和次类观测的可走地图（roadmap），并更新 mapprimary_matrix / mapsecondary_matrix 第3通道不可走标记。
        
        主类观测：apply_center_mask=True，会对中心 ±3 区域特殊处理
        次类观测：apply_center_mask=False
        同时统计各自可走格子数量 Map_AllNum_primary / Map_AllNum_secondary
        """
        ## roadmap实际上是只存在主类观测或者次类观测的资源分布图
        # ------------------- 主类观测 roadmap -------------------
        self.generate_roadmap(matrix_type='primary', apply_center_mask=True)

        # ------------------- 次类观测 roadmap -------------------
        self.generate_roadmap(matrix_type='secondary', apply_center_mask=False)

            
            



    def roadmapCreatv0(self):
        # 假设 access_matrix 是一个 2D numpy 数组
        access_matrix = self.mapprimary_matrix[:, :, 0].copy()  # 取出第三个通道的矩阵
        # 找出非零元素的位置（即主类观测曾经出现过的格子）
        nonzero_mask = access_matrix != 0

        # 在 mapprimary_matrix 的第 4 通道（scan_count）对应位置赋值
        self.mapprimary_matrix[:, :, 4][nonzero_mask] = self.scan_count_Ok * 2

        # 初始化全为 True 的布尔地图
        self.primary_raodmap = np.ones((self.height, self.width), dtype=bool)
        self.secondary_raodmap = np.ones((self.height, self.width), dtype=bool)
        # 找出 access_matrix 中值为 0 的位置
        # 获取中心坐标
        center_y, center_x = self.get_index(0, 0)

        # 在中心点周围 ±3 的范围内设置为 2（处理边界）
        y_start = max(center_y - 3, 0)
        y_end = min(center_y + 4, self.height)
        x_start = max(center_x - 3, 0)
        x_end = min(center_x + 4, self.width)
        
        access_matrix[y_start:y_end, x_start:x_end] = 2

        # 判断 access_matrix 中非零元素个数是否大于 300
        nonzero_count = np.count_nonzero(access_matrix)
        mapmodiF=False
        if nonzero_count > 200:   ## nonzero_count > 500+49*2
            mapmodiF=True
            self.Map_AllNum=nonzero_count
            print("access_matrix 非零元素数量大于 300")
        else:
            print("access_matrix 非零元素数量不大于 300")

        if mapmodiF:
            zero_coords = (access_matrix == 0)

            # 在这些位置上设置为 False
            self.primary_raodmap[zero_coords] = False
            
            self.mapprimary_matrix[:, :, 3][~self.primary_raodmap] = -1
    

    def roadmapCreat(self):
        # self.roadmapCreatv0()   ## 版本0
        self.roadmapCreatv1()
    
    def setclouncloxiangxian(self):
        """
        随机从一个象限开始，按顺时针或逆时针顺序排列四象限。
        返回格式如 [(dx, dy), ...]
        """
        # 顺时针：Ⅰ→Ⅱ→Ⅲ→Ⅳ
        cw = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        ccw = [(1, 1), (1, -1), (-1, -1), (-1, 1)]

        base = random.randint(0, 3)
        if random.random() < 0.5:
            quadrants = cw[base:] + cw[:base]  # 顺时针旋转
        else:
            quadrants = ccw[base:] + ccw[:base]  # 逆时针旋转
        return quadrants
    def set_tarnewsub1(self,valid_true_indices):
        center_y, center_x = self.get_index(0, 0)

        # 预分类所有点到四个象限
        quadrant_points = defaultdict(list)

        for y, x in valid_true_indices:
            dy = y - center_y
            dx = x - center_x

            if dx == 0 and dy == 0:
                continue  # 中心点本身跳过
            elif dx == 0:
                dx = random.choice([-1, 1])  # 中心轴：随机左右
            elif dy == 0:
                dy = random.choice([-1, 1])  # 中心轴：随机上下

            qkey = (
                1 if dx > 0 else -1,
                1 if dy > 0 else -1
            )
            quadrant_points[qkey].append((y, x))
        return quadrant_points


    # def select_points_by_grid(self,points, grid_size=10, min_cells=2, max_cells=4):
    #     # 按网格划分点
    #     grid_cells = defaultdict(list)
    #     for y, x in points:
    #         cell_y = y // grid_size
    #         cell_x = x // grid_size
    #         grid_cells[(cell_y, cell_x)].append((y, x))

    #     all_cells = list(grid_cells.keys())
    #     num_cells = random.randint(min_cells, max_cells)
    #     chosen_cells = random.sample(all_cells, min(num_cells, len(all_cells)))

    #     selected_points = []
    #     for cell in chosen_cells:
    #         pts = grid_cells[cell]
    #         selected_points.append(random.choice(pts))

    #     return selected_points
    

    def select_points_by_grid(self, points, grid_size=10, min_cells=2, max_cells=4,sam_num=1):
        """
        按 grid_size 大小将 points 划分到网格单元中，
        只从含有点的网格单元中随机选取 min_cells~max_cells 个单元，
        并从每个选中的单元随机挑一个点返回。

        参数:
            points: List of (y, x) 坐标点列表
            grid_size: 网格单元大小，默认10
            min_cells: 最少选多少个网格单元，默认2
            max_cells: 最多选多少个网格单元，默认4

        返回:
            selected_points: 选中的点列表
        """

        # 1. 按网格划分点，存储到 dict，key=(cell_y, cell_x)，value=[(y, x), ...]
        grid_cells = defaultdict(list)
        for y, x in points:
            cell_y = y // grid_size
            cell_x = x // grid_size
            grid_cells[(cell_y, cell_x)].append((y, x))

        # 2. 获取所有非空网格单元
        all_cells = list(grid_cells.keys())

        # 3. 计算要随机选择的网格单元数（不能超过已有的单元数）
        num_cells = random.randint(min_cells, max_cells)
        num_cells = min(num_cells, len(all_cells))

        if num_cells == 0:
            return []  # 没有点，直接返回空列表


        ## 强制优先附近搜索
        # 必须包含的单元格
        required_cells = [(0, 0), (1, 0), (0, 1), (1, 1)]

        # 从 all_cells 中去除 required_cells，避免重复抽取
        remaining_cells = [cell for cell in all_cells if cell not in required_cells]

        # 需要随机抽取的数量
        num_to_sample = max(0, num_cells - len(required_cells))

        # 随机抽取剩余的单元格
        random_sampled = random.sample(remaining_cells, num_to_sample)

        # 合并为最终结果
        chosen_cells = required_cells + random_sampled
        # # 4. 随机抽取网格单元
        # chosen_cells = random.sample(all_cells, num_cells)

        # 5. 从每个选中的网格单元随机选一个点
        selected_points = []
        for cell in chosen_cells:
            pts = grid_cells[cell]
            if len(pts)>sam_num:
                selected = random.sample(pts, sam_num)
                selected_points.extend(selected)  # 注意是 extend 而不是 append

        return selected_points
    
    def filter_far_enough(self, points, min_distance=8):
        filtered = []
        points = list(points)  # 确保可以索引/修改

        while points:
            base_point = points.pop(0)
            filtered.append(base_point)

            # 过滤掉与 base_point 距离太近的点，不再进入后续循环
            points = [
                (y, x) for (y, x) in points
                if np.hypot(y - base_point[0], x - base_point[1]) >= min_distance
            ]

        return filtered
    def modify_samplepoint(self,close_points):
        if close_points:
            sample_num = min(len(close_points), random.randint(5, 18))
            sampled_points = random.sample(close_points, sample_num)
            filtered_points=self.filter_far_enough(sampled_points)

        else:
            filtered_points = []
        return filtered_points
    def set_tarnewsub0old2(self,quadrants,quadrant_points):
        # 按距离优化版本：

        temptar = []
        center_y, center_x = self.get_index(0, 0)
        for dx, dy in quadrants:
            points_in_q = quadrant_points.get((dx, dy), [])
            if not points_in_q:
                continue
            
            point1=[]
            dis11=random.randint(15,20)
            ordis1=random.randint(5,10)
            if self.wide_search:
                rangeL1=5
            else:
                rangeL1=3
            for i1 in range(rangeL1):
                if dis11>50 and ordis1>50:
                    break

                close_points = [
                                    (y, x) for (y, x) in points_in_q
                                    if (np.hypot(y - center_y, x - center_x) <= dis11)
                                    and np.hypot(y - center_y, x - center_x) > ordis1
                                ]
                ordis1=dis11+random.randint(2,3)
                dis11=dis11+random.randint(12,18)
                if len(close_points):
                    sample=self.modify_samplepoint(close_points)
                    point1.extend(sample)
            temptar.extend(point1)

            # in_quadrant = close_points if close_points else points_in_q
            # if not in_quadrant:
            #     continue
            
            # if  self.wide_search:
            #     sample= self.select_points_by_grid(in_quadrant, grid_size=15, min_cells=7, max_cells=10,sam_num=2)  #random.randint(1,2)  
            #     #之前是min_cells=5, max_cells=10，sam_num=1 稳定 不考虑35距离的分层
            # else:
            #     sample= self.select_points_by_grid(in_quadrant, grid_size=10, min_cells=2, max_cells=4)
            # temptar.extend(sample)
        return temptar
        

    def set_tarnewsub0old1(self,quadrants,quadrant_points):

        ## 原始版本
        temptar = []
        center_y, center_x = self.get_index(0, 0)
        for dx, dy in quadrants:
            points_in_q = quadrant_points.get((dx, dy), [])
            if not points_in_q:
                continue

            # 优先选距离中心 ≤30 的点
            if  self.wide_search:
                close_points = [
                                    (y, x) for (y, x) in points_in_q
                                    if (abs(y - center_y) <= 50 and abs(x - center_x) <= 50)
                                    and np.hypot(y - center_y, x - center_x) > 15
                                ]
            else:
                close_points = [
                    (y, x) for (y, x) in points_in_q
                    if (abs(y - center_y) <= 30 and abs(x - center_x) <= 30)
                    and np.hypot(y - center_y, x - center_x) > 10
                ]

            in_quadrant = close_points if close_points else points_in_q
            if not in_quadrant:
                continue
            
            if  self.wide_search:
                sample= self.select_points_by_grid(in_quadrant, grid_size=15, min_cells=7, max_cells=10,sam_num=2)  #random.randint(1,2)  
                #之前是min_cells=5, max_cells=10，sam_num=1 稳定 不考虑35距离的分层
            else:
                sample= self.select_points_by_grid(in_quadrant, grid_size=10, min_cells=2, max_cells=4)
            temptar.extend(sample)
        return temptar
    def set_tarnewsub0(self,valid_true_indices):
        # 在你的 else 分支中添加以下逻辑
        temptar = []
        

        quadrants = self.setclouncloxiangxian()
        # 预分类所有点到四个象限
        quadrant_points=self.set_tarnewsub1(valid_true_indices)
        ## old version
        # temptar=self.set_tarnewsub0old1(quadrants,quadrant_points)
        temptar=self.set_tarnewsub0old2(quadrants,quadrant_points)
        
        return temptar
    def selctbydis(self,temp2_sorted,x0=0,y0=0,dis=30):
        temp2_far = []
        temp2_near = []

        for point in temp2_sorted:
            distance = math.hypot(point[0]-x0, point[1]-y0)
            if distance > dis:
                temp2_far.append(point)
            else:
                temp2_near.append(point)
        return temp2_far,temp2_near
    def updatepathv2(self, near_points, far_points):
        full_path = []

        if near_points and far_points:  # 更Pythonic的非空判断
            # nearpath = self.greedy_path(near_points)
            nearpath= self.smooth_path_by_direction(near_points)
            nearpath = self.greedy_path(nearpath,filterF=False)
            # nearpath= self.smooth_path_by_direction(nearpath)
            # nearpath = self.greedy_path(nearpath)
            # 如果 nearpath 是空的，提前返回空路径，避免后面访问 nearpath[-1] 出错
            if not nearpath:
                return []

            # 将 nearpath 的终点作为 farpath 的起点
            far_points.insert(0, nearpath[-1])
            farpath= self.smooth_path_by_direction(far_points)
            farpath = self.greedy_path(farpath,filterF=False)
            # farpath = self.greedy_path(far_points)

            # farpath = self.greedy_path(farpath)
            if farpath and nearpath[-1] == farpath[0]:
                full_path = nearpath + farpath[1:]
            else:
                full_path = nearpath + farpath
            full_path=self.remove_close_following_points(full_path, min_distance=10)
            # full_path= self.smooth_path_by_direction(full_path)    
            # full_path=self.greedy_path(full_path,filterF=False)
        return full_path
    def remove_close_following_points(self, points, min_distance=15):
        if not points:
            return []

        keep = [True] * len(points)

        for i in range(len(points)):
            if not keep[i]:
                continue  # 已被前面排除，就不用再作为基准比较
            for j in range(i + 1, len(points)):
                if keep[j] and math.hypot(points[j][0] - points[i][0], points[j][1] - points[i][1]) < min_distance:
                    keep[j] = False  # 标记为删除

        return [pt for k, pt in zip(keep, points) if k]
    def set_tarnew(self,inx=0, iny=0,matrix_type='primary'):
        ## 依据到达时间（还没去过的地方）以及总记录图标（出现过的位置）给出一系列目标
        """根据给定的 (x, y) 和 access_matrix、map_matrix 选择一个坐标"""
        self.PrimaryTarList=[]
        self.SecondaryTarList=[]
        self.update_access_matrix_matrix(int(time.time()))
        index_y, index_x = self.get_index(inx, iny)
        if matrix_type == 'primary':
            ## 主类观测浏览记录  走过的地方
            access_matrix=self.mapprimary_matrix[:, :, 3]
            ## 全局主类观测  m
            map_matrix=self.mapprimary_matrix[:, :, 0]
            # ## 主类观测记录 ## 当前去过的
            # record_matrix=self.mapprimary_matrix[:, :, 2].astype(bool)

        elif matrix_type == 'secondary':
            access_matrix=self.mapsecondary_matrix[:, :, 3]
            map_matrix=self.mapsecondary_matrix[:, :, 0]
            # record_matrix=self.mapsecondary_matrix[:, :, 2].astype(bool)



        ## 提取没去过的地方
        zero_indices = np.argwhere(access_matrix == 0)
        ## 注意返回的的是，row（纵坐标（行索引）），col（横坐标（列索引））
        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:

            ## 全部访问过，则认为默认用全部坐标都考虑在内
            ## 直接跳出
            return 

        
        # 检查这些未访问位置是否有（全局记录中）有值
        mask = map_matrix[zero_indices[:, 0], zero_indices[:, 1]] > 0
        valid_true_indices = zero_indices[mask]

        if len(valid_true_indices) > 0:
            ## 添加
            ## 1.  center_y, center_x为圆心，依据四象限，依次随机提取坐标,
            ## 随机提取规则如下，实际提取可以认为是一个随机游走，比如随机到一象限
            ## 在该象限距离center_y, center_x 30以内随机挑选一个点，然后在距离该点的10以外（最好10 到20）
            ## 若没有（10 到20）中没有，则10以外即可，依据上述操作，在该象限随机提取2-4个点（若存在）
            ## 没有的话，则进入下一个象限，继续上面的操作，直到提取一系列点，保存到temptar中
            # 记录倒temptar中
            center_y, center_x = self.get_index(0, 0)
            temptar=self.set_tarnewsub0(valid_true_indices)
            # finalx,finaly=self.get_coordinates(corsel[0], corsel[1])
            ## 直接返回地图范围，不是这里的indx
            if len(temptar)>4:
                temp2 = []
                # 转换为坐标系下的点 (tarx, tary)
                # temp2.append((0, 0))
                for y, x in temptar:
                    x0, y0 = self.get_coordinates(y, x)
                    temp2.append((x0, y0))
                # 按距离原点排序
                # temp2_sorted = sorted(temp2, key=lambda p: (p[0]**2 + p[1]**2)**0.5)
                temp2_sorted = temp2
                far_points, near_points = self.selctbydis(temp2_sorted,0, 0, dis=35)
                if matrix_type == 'primary':
                    # orpath=temp2_sorted
                    # self.print_distances(temp2_sorted)
                    ## 原始的
                    # temp2_sorted=self.greedy_path(temp2_sorted)
                    # self.plot_paths(orpath,temp2_sorted) 
                    # temp2_sorted1=self.greedy_path(temp2_sorted)

                    temp3=self.updatepathv2(near_points,far_points)
                    # self.print_distances(temp2_sorted)    ## 给出距离
                    # self.plot_paths(temp2_sorted,temp2_sorted1)  ## 画图

                    # if len(temp3)>0 and self.wide_search and random.random()<0.6:
                    if len(temp3)>0  and random.random()<0.6:
                        temp2_sorted1=temp3
                    else:
                        temp2_sorted=self.greedy_path(temp2_sorted)
                        # self.plot_paths(orpath,temp2_sorted) 
                        temp2_sorted1=self.greedy_path(temp2_sorted)
                    # self.plot_paths(orpath,temp3)
                    # self.plot_paths(temp2_sorted1,temp3)
                    # self.plot_paths(temp2_sorted1,temp4)
                    temp2_sorted1.insert(0, (inx, iny))
                    insert_offset = random.randint(5, 7)
                    if len(temp2_sorted1) > insert_offset:
                        insert_index = len(temp2_sorted1) - insert_offset
                        temp2_sorted1.insert(insert_index, (inx, iny))
                    # temp2_sorted1.insert(random.randint(-7,-5), (0, 0))

                    self.PrimaryTarList=temp2_sorted1
                else:
                    self.SecondaryTarList=temp2_sorted
        else:
            ## 未完
            return 
    


    def set_tarnewQick(self,inx=0, iny=0,matrix_type='primary'):
        ## 依据到达时间（还没去过的地方）以及总记录图标（出现过的位置）给出一系列目标
        """根据给定的 (x, y) 和 access_matrix、map_matrix 选择一个坐标"""
        self.PrimaryTarListQick=[]
        self.SecondaryTarListQick=[]
        self.update_access_matrix_matrix(int(time.time()))
        index_y, index_x = self.get_index(inx, iny)

        access_matrix, map_matrix = self.get_matrices(matrix_type)
        # ## old version
        # if matrix_type == 'primary':
        #     ## 主类观测浏览记录  走过的地方
        #     access_matrix=self.mapprimary_matrix[:, :, 3]
        #     ## 全局主类观测  m
        #     map_matrix=self.mapprimary_matrix[:, :, 0]
        #     # ## 主类观测记录 ## 当前去过的
        #     # record_matrix=self.mapprimary_matrix[:, :, 2].astype(bool)

        # elif matrix_type == 'secondary':
        #     access_matrix=self.mapsecondary_matrix[:, :, 3]
        #     map_matrix=self.mapsecondary_matrix[:, :, 0]
        #     # record_matrix=self.mapsecondary_matrix[:, :, 2].astype(bool)

        ## 已经转换好了
        if self.wide_search:
            ## 扩展范围模式，可以远点
            ok_Tar=self.select_coordinateeasyQick(inx,iny,matrix_type, radius=30,ranmnum=20)
        else:
            ok_Tar=self.select_coordinateeasyQick(inx,iny,matrix_type, radius=15,ranmnum=20)
        # ok_Tar
        if len(ok_Tar)>4:
            # temp2_sorted=self.greedy_path(ok_Tar,dis=10)
            temp2_sorted=self.greedy_path(ok_Tar,dis=10)
            # temp2_sorted=self.smooth_path_by_direction(ok_Tar)
            # self.plot_paths(ok_Tar,temp2_sorted)
            temp2_sorted.append((0,0))
            if matrix_type == 'primary':
                self.PrimaryTarListQick=temp2_sorted
            else:
                self.SecondaryTarListQick=temp2_sorted
        
        a=1

    def get_next_unvisited_target(self, temp1, count1):
        """
        从 temp1 中查找第一个 vist_maxtrix 为 False 的目标，
        并在此过程中移除所有 vist_maxtrix 为 True 的目标（表示已访问）。

        参数:
            temp1: 目标点列表 [(x1, y1), (x2, y2), ...]
            count1: 当前索引位置

        返回:
            (tarx, tary): 第一个未访问的目标坐标
            count1: 更新后的索引（用于后续调用）
            None, count1: 如果没有找到合适目标
        """
        while count1 < len(temp1):
            tarx, tary = temp1[count1]
            if (tarx, tary) != (0, 0):
                index_y, index_x = self.get_index(tarx, tary)
                if not self.vist_maxtrix[index_y, index_x]:
                    return (tarx, tary), count1  # 找到了未访问的点，返回
                else:
                    if temp1[count1] in self.PrimaryTarList:
                        self.PrimaryTarList.remove(temp1[count1])
            count1 += 1

        return None, count1  # 没找到未访问点

    def select_TarxTary(self,count1,matrix_type='primary',radius=30):

        if matrix_type == 'primary':
            temp1=self.PrimaryTarList
        else:
            temp1=self.SecondaryTarList
        if count1>9 and count1%5==1 and count1>len(temp1):
            print('超远选取')
            if self.wide_search:
                return self.select_coordinateeasyv2(matrix_type,42)
            else:
                return self.select_coordinateeasyv2(matrix_type,35)
        if abs(self.getvist_percent()-self.vistpercent)<0.01 and count1>int(len(temp1)*0.75):
            
            tarx, tary=self.vistslect()
            if tarx:
                return tarx, tary

        if count1<len(temp1):
            target, count1 = self.get_next_unvisited_target(temp1, count1)
            if target is not None:
                tarx, tary = target
                return tarx, tary
            else:
                print("没有未访问的目标")
                return self.select_coordinateeasyv3(matrix_type,40)
            # return temp1[count1]  ## old
        else:
            return self.select_coordinateeasyv3(matrix_type,40)
            # return self.select_coordinateeasy(matrix_type,45)

    def select_TarxTary_Qick(self,count1,inx=0,iny=0,matrix_type='primary',radius=30):

        if matrix_type == 'primary':
            temp1=self.PrimaryTarListQick
        else:
            temp1=self.SecondaryTarListQick

        if count1<len(temp1):
            return temp1[count1]
        else:
            return self.select_coordinateeasyQick(inx,iny,matrix_type,radius)
            

    # 计算两个点之间的欧几里得距离
    def gred_distance(self,p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    # 贪心重排
    def greedy_path(self,points,filterF=True,dis=15):
        start = points[0]
        unvisited = points[1:]  # 除了起点外的所有点
        path = [start]
        current = start

        while unvisited:
            next_point = min(unvisited, key=lambda p: self.gred_distance(current, p))
            path.append(next_point)
            unvisited.remove(next_point)
            current = next_point
        if self.wide_search:
            ## 去除就离超过15的点
            if filterF:
                filtered_path = self.filter_close_points(path,dis)
            else:
                filtered_path=path
            return filtered_path
        else:
            return path
    def filter_close_points(self, path, min_distance=10):
        if not path:
            return []

        filtered = [path[0]]
        for point in path[1:]:
            if self.gred_distance(filtered[-1], point) > min_distance:
                filtered.append(point)
        return filtered
    def print_distances(self, inpath):
        print("相邻点之间的距离：")
        for i in range(len(inpath) - 1):
            p1, p2 = inpath[i], inpath[i + 1]
            dist = self.gred_distance(p1, p2)
            print(f"{p1} -> {p2} 距离: {dist:.2f}")
    def plot_paths(self,points1, points2):
        fig, ax = plt.subplots(figsize=(10, 6))

        # 原始路径 points1
        x0, y0 = zip(*points1)
        ax.plot(x0, y0, 'o--', color='gray', label='or')
        for i, (x, y) in enumerate(points1):
            ax.text(x + 1, y + 1, str(i), fontsize=8, color='gray')

        # 优化路径 points2
        x1, y1 = zip(*points2)
        ax.plot(x1, y1, 'o-', color='blue', label='update')
        for i, (x, y) in enumerate(points2):
            ax.text(x - 1, y - 1, str(i), fontsize=8, color='blue')

        ax.set_title("or vs update")
        ax.legend()
        ax.grid(True)
        plt.axis('equal')
        plt.show()

    def get_navigation_matrix(self, matrix_type='primary', exclude_visited=True, custom_matrix=None):
        """
        获取用于路径规划的导航矩阵（布尔矩阵）。

        参数：
            matrix_type : 'primary' 或 'secondary'，用于选择默认导航矩阵
            exclude_visited : 是否把已访问区域排除（False表示全局可走）
            custom_matrix : 可选的自定义布尔矩阵，优先使用此矩阵

        返回：
            nav_matrix : 布尔矩阵，True表示可走，False表示不可走
        """
        # 优先使用自定义矩阵
        if custom_matrix is not None:
            nav_matrix = custom_matrix.copy()
        else:
            if matrix_type == 'primary':
                nav_matrix = self.primary_raodmap.copy()
            elif matrix_type == 'secondary':
                nav_matrix = self.secondary_raodmap.copy()
            else:
                raise ValueError("matrix_type 必须为 'primary' 或 'secondary'")

        if exclude_visited:
            nav_matrix[self.vist_maxtrix] = False

        return nav_matrix

    def compute_visited_grid(self,nav_matrix, grid_size=6, threshold=0.85):
        """
        将导航矩阵(nav_matrix)进行网格化，生成网格化的访问状态矩阵。

        逻辑：
            - 将 nav_matrix 划分为 grid_size x grid_size 的小块。
            - 计算每个小块中不可走格子的比例。
            - 如果某个小块中不可走比例 >= threshold，则该小块在 visited_grid 中标记为 True，
            表示“已访问或不可走”；否则标记为 False，表示“可走且未访问”。

        参数：
            nav_matrix : np.ndarray(bool)
                原始导航矩阵，True 表示可走，False 表示不可走。
            grid_size : int, 可选
                每个网格块的大小，默认为 6。
            threshold : float, 可选
                网格块中不可走格子比例超过该阈值时，将整个网格块标记为已访问，默认为 0.85。

        返回：
            visited_grid : np.ndarray(bool)
                网格化后的访问状态矩阵：
                    True  = 已访问或不可走
                    False = 可走且未访问
        """
        h, w = nav_matrix.shape
        h_trim = (h // grid_size) * grid_size
        w_trim = (w // grid_size) * grid_size
        nav_trim = nav_matrix[:h_trim, :w_trim]

        # reshape 成四维：网格行, 网格内行, 网格列, 网格内列
        blocks = nav_trim.reshape(h_trim // grid_size, grid_size, w_trim // grid_size, grid_size)

        # 计算每个网格块不可走的比例
        blocked_ratio = 1 - blocks  # False=不可走 → 1
        blocked_ratio = blocked_ratio.sum(axis=(1, 3)) / (grid_size ** 2)

        # 阈值判断：不可走比例大于 threshold，则整个网格块标记为 True（已访问/不可走）
        visited_grid = blocked_ratio >= threshold

        return visited_grid

    def mark_line_visited(self, visited_grid, y0, x0, y1, x1):
        """沿直线从 (y0,x0) 到 (y1,x1) 标记所有网格为已访问"""
        dy = y1 - y0
        dx = x1 - x0
        steps = max(abs(dy), abs(dx))
        if steps == 0:
            visited_grid[y0, x0] = True
            return
        ys = np.linspace(y0, y1, steps+1, dtype=int)
        xs = np.linspace(x0, x1, steps+1, dtype=int)
        visited_grid[ys, xs] = True
    def plan_global_route(self, start_x, start_y, matrix_type='primary', grid_size=6, step_min=6, step_max=18, top_n=16, angle_thresh_deg=60):
            """
            基于 nav_matrix 和 vist_maxtrix，规划一条尽可能遍历全局的路径（向量化选取下一个网格）。
            
            参数:
                start_x, start_y: 起点坐标
                matrix_type: 'primary' 或 'secondary'
                grid_size: 网格大小
                step_min, step_max: 步长范围
                top_n: 候选最近网格数
                angle_thresh_deg: 与当前方向夹角阈值（度）
            
            返回:
                route: list of (y, x), 路径点列表
            """
            nav_matrix = self.get_navigation_matrix(matrix_type=matrix_type)
            ## 有逆反，所以visit-True表示去过
            visited_grid = self.compute_visited_grid(nav_matrix, grid_size=grid_size, threshold=0.85)

            index_y, index_x = self.get_index(start_x, start_y)
            grid_y, grid_x = index_y // grid_size, index_x // grid_size
            step_min, step_max=step_min // grid_size, step_max // grid_size
            route = [(index_y, index_x)]
            max_steps = self.height * self.width

            angle = np.random.uniform(0, 2 * np.pi)  # 随机角度，弧度
            prev_direction = np.array([np.cos(angle), np.sin(angle)], dtype=float)

            for _ in range(max_steps):
                # 找到所有未访问网格
                candidates = np.argwhere(visited_grid == False)
                if len(candidates) == 0:
                    break

                
                # 计算候选网格相对当前位置的方向和步长
                rel_positions = candidates - np.array([grid_y, grid_x])
                dists = np.linalg.norm(rel_positions, axis=1)

                # 先筛选步长在 step_min ~ step_max 范围内的候选
                step_mask = (dists >= step_min) & (dists <= step_max)
                step_candidates = candidates[step_mask]

                if len(step_candidates) > 0:
                    # 如果有满足步长的候选，使用这些作为 top_candidates
                    top_candidates = step_candidates
                else:
                    # 否则退回到原来的 top_n 最近欧氏距离
                    top_indices = np.argsort(dists)[:top_n]
                    top_candidates = candidates[top_indices]
                # 计算每个候选网格与当前位置的欧氏距离
                # dists = np.sum((candidates - np.array([grid_y, grid_x]))**2, axis=1)
                # top_indices = np.argsort(dists)[:top_n]
                # top_candidates = candidates[top_indices]

                # 计算每个候选网格的方向单位向量
                directions = top_candidates - np.array([grid_y, grid_x])
                norms = np.linalg.norm(directions, axis=1, keepdims=True)
                norms[norms == 0] = 1
                unit_directions = directions / norms

                # 计算与 prev_direction 的夹角
                dot_products = unit_directions @ prev_direction
                dot_products = np.clip(dot_products, -1.0, 1.0)
                angles = np.arccos(dot_products)  # 弧度
                angle_thresh = np.deg2rad(angle_thresh_deg)
                valid_idx = np.where(angles <= angle_thresh)[0]

                # 选择下一个网格
                if len(valid_idx) > 0:
                    chosen_idx = np.random.choice(valid_idx)
                else:
                    chosen_idx = np.random.choice(len(top_candidates))

                next_grid_y, next_grid_x = top_candidates[chosen_idx]

                # self.mark_line_visited(visited_grid, grid_y, grid_x, next_grid_y, next_grid_x)

                visited_grid[next_grid_y, next_grid_x] = True

                # 映射回原始坐标
                next_y = next_grid_y * grid_size + grid_size // 2
                next_x = next_grid_x * grid_size + grid_size // 2

                route.append((next_y, next_x))

                # 更新方向
                prev_direction = np.array([next_grid_y - grid_y, next_grid_x - grid_x], dtype=float)
                if np.linalg.norm(prev_direction) != 0:
                    prev_direction /= np.linalg.norm(prev_direction)

                # 更新当前位置网格
                grid_y, grid_x = next_grid_y, next_grid_x

                # 可以在实际游走时更新 vist_maxtrix，不在这里修改

            # 保存全局路径

            # 重新排列 route
            route = self.reorder_route_nearest(route)
            self.global_route = route
            return route
        
    def reorder_route_nearest(self,route):
        """
        route: list of (y, x)
        返回: 按最近邻重新排列的 route
        """
        if not route:
            return []

        remaining = route[1:]  # 起点保留，剩下点待排序
        ordered = [route[0]]   # 排序后的列表，从起点开始

        while remaining:
            last_y, last_x = ordered[-1]
            # 找离上一个点最近的点
            dists = [np.hypot(y - last_y, x - last_x) for y, x in remaining]
            min_idx = np.argmin(dists)
            ordered.append(remaining.pop(min_idx))  # 加入最近点，并从待排序中移除

        return ordered
    
    def plan_global_route_v2(self, start_x, start_y, matrix_type='primary',
                         radius_min=3, radius_max=9, max_steps=5000,
                         angle_thresh_deg=75):
        """
        基于原始 visit_matrix，在局部区域上动态规划全局路径。
        思路：
            1. 每个落点附近 ±radius_min 范围设置为 False（视为已访问）
            2. 下一个点在 >radius_min 且 <=radius_max 范围内的边缘挑选
            3. 没有合适点则逐步拓宽范围
            4. 方向尽量平滑（使用 angle_thresh_deg 控制）

        参数:
            start_x, start_y: 起点坐标
            matrix_type: 'primary' 或 'secondary'
            radius_min, radius_max: 搜索步长范围（像素级）
            max_steps: 最大步数
            angle_thresh_deg: 方向变化角阈值
        返回:
            route: list[(y, x)] 路径点序列
        """

        nav_matrix = self.get_navigation_matrix(matrix_type=matrix_type)
        height, width = nav_matrix.shape
        temp_visit = nav_matrix.copy() 
        def mark_visited(y, x, r=3):
            """将落点(y,x)周围半径r区域标记为False"""
            y0, y1 = max(0, y - r), min(height, y + r + 1)
            x0, x1 = max(0, x - r), min(width, x + r + 1)
            temp_visit[y0:y1, x0:x1] = False

        def find_candidates(y, x, rmin, rmax):
            """返回满足条件的候选点索引数组"""
            ys, xs = np.where(temp_visit)
            rel_y, rel_x = ys - y, xs - x
            dists = np.hypot(rel_y, rel_x)
            mask = (dists > rmin) & (dists <= rmax)
            return np.stack([ys[mask], xs[mask]], axis=1) if np.any(mask) else np.empty((0, 2), int)

        ## 初始化
        # start_y, start_x = int(start_y), int(start_x)
        start_y, start_x = self.get_index(start_x, start_y)
        mark_visited(start_y, start_x, radius_min)
        route = [(start_y, start_x)]

        angle = np.random.uniform(0, 2 * np.pi)
        prev_dir = np.array([np.cos(angle), np.sin(angle)], dtype=float)

        for _ in range(max_steps):
            candidates = find_candidates(start_y, start_x, radius_min, radius_max)
            if len(candidates) == 0:
                # 拓宽范围继续搜索
                for r in range(radius_max + 3, radius_max + 30, 3):
                    candidates = find_candidates(start_y, start_x, radius_min, r)
                    if len(candidates) > 0:
                        break
                if len(candidates) == 0:
                    break  # 没有可走的区域

            # 方向筛选
            rel_vecs = candidates - np.array([start_y, start_x])
            norms = np.linalg.norm(rel_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1
            unit_dirs = rel_vecs / norms
            dots = np.clip(unit_dirs @ prev_dir, -1.0, 1.0)
            angles = np.arccos(dots)
            valid = np.where(angles <= np.deg2rad(angle_thresh_deg))[0]
            if len(valid) == 0:
                valid = np.arange(len(candidates))

            # 从合法方向随机挑选下一个点
            next_y, next_x = candidates[np.random.choice(valid)]
            mark_visited(next_y, next_x, radius_min)

            # 标记上一个点到当前点之间的连线区域
            num = int(np.hypot(next_y - start_y, next_x - start_x))
            for i in range(num + 1):
                iy = int(start_y + (next_y - start_y) * i / num)
                ix = int(start_x + (next_x - start_x) * i / num)
                mark_visited(iy, ix, radius_min)

            # 更新方向、位置、路径
            new_dir = np.array([next_y - start_y, next_x - start_x], dtype=float)
            if np.linalg.norm(new_dir) != 0:
                prev_dir = new_dir / np.linalg.norm(new_dir)

            start_y, start_x = next_y, next_x
            route.append((next_y, next_x))

        self.global_route = route
        # 统计变化情况
        changed_mask = (nav_matrix == True) & (temp_visit == False)
        changed_count = np.count_nonzero(changed_mask)
        total_true = np.count_nonzero(nav_matrix)

        coverage_ratio = changed_count / total_true if total_true > 0 else 0.0

        print(f"规划中共访问 {changed_count} / {total_true} 个可行区域，覆盖率: {coverage_ratio*100:.2f}%")

        return route


    def plan_local_route(self,start_x, start_y, temp_visit, nav_matrix,
                        radius_min=3, radius_max=9, max_steps=5000,
                        angle_thresh_deg=75):
        """
        基于传入的 temp_visit 和 nav_matrix，从 start_x, start_y 做局部路径规划。

        参数:
            start_x, start_y: 起点
            temp_visit: 临时访问矩阵（True表示可走）
            nav_matrix: 原始导航矩阵
            radius_min, radius_max: 步长范围
            max_steps: 最大步数
            angle_thresh_deg: 与上一步方向夹角阈值

        返回:
            route: [(y, x)] 路径列表
            temp_visit: 更新后的临时访问矩阵
        """

        height, width = nav_matrix.shape
        temp_visit = temp_visit.copy()  # 避免修改外部

        def mark_visited(y, x, r=3):
            y0, y1 = max(0, y - r), min(height, y + r + 1)
            x0, x1 = max(0, x - r), min(width, x + r + 1)
            temp_visit[y0:y1, x0:x1] = False

        def find_candidates(y, x, rmin, rmax):
            ys, xs = np.where(temp_visit)
            rel_y, rel_x = ys - y, xs - x
            dists = np.hypot(rel_y, rel_x)
            mask = (dists > rmin) & (dists <= rmax)
            return np.stack([ys[mask], xs[mask]], axis=1) if np.any(mask) else np.empty((0, 2), int)

        # 坐标转索引
        start_y, start_x = int(start_y), int(start_x)
        mark_visited(start_y, start_x, radius_min)
        route = [(start_y, start_x)]

        angle = np.random.uniform(0, 2 * np.pi)
        prev_dir = np.array([np.cos(angle), np.sin(angle)], dtype=float)

        for _ in range(max_steps):
            candidates = find_candidates(start_y, start_x, radius_min, radius_max)
            if len(candidates) == 0:
                for r in range(radius_max + 3, radius_max + 30, 3):
                    candidates = find_candidates(start_y, start_x, radius_min, r)
                    if len(candidates) > 0:
                        break
                if len(candidates) == 0:
                    break

            rel_vecs = candidates - np.array([start_y, start_x])
            norms = np.linalg.norm(rel_vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1
            unit_dirs = rel_vecs / norms
            dots = np.clip(unit_dirs @ prev_dir, -1.0, 1.0)
            angles = np.arccos(dots)
            valid = np.where(angles <= np.deg2rad(angle_thresh_deg))[0]
            if len(valid) == 0:
                valid = np.arange(len(candidates))

            next_y, next_x = candidates[np.random.choice(valid)]
            mark_visited(next_y, next_x, radius_min)

            num = int(np.hypot(next_y - start_y, next_x - start_x))
            for i in range(num + 1):
                iy = int(start_y + (next_y - start_y) * i / num)
                ix = int(start_x + (next_x - start_x) * i / num)
                mark_visited(iy, ix, radius_min)

            new_dir = np.array([next_y - start_y, next_x - start_x], dtype=float)
            if np.linalg.norm(new_dir) != 0:
                prev_dir = new_dir / np.linalg.norm(new_dir)

            start_y, start_x = next_y, next_x
            route.append((next_y, next_x))

        return route, temp_visit

    def plan_global_route_v3(self, start_x, start_y, matrix_type='primary',
                            radius_path=20, radius_min=3, radius_max=9,
                            max_steps_local=500, max_steps_global=5000,
                            angle_thresh_deg=60):
        """
        双阶段全局路径规划：
            1. 起点附近 ±radius_path 区域先局部游走
            2. 局部完成后以最后一点为起点，继续全局规划
        """

        # 获取原始矩阵
        nav_matrix = self.get_navigation_matrix(matrix_type=matrix_type)
        height, width = nav_matrix.shape
        temp_visit = nav_matrix.copy()

        # 起点索引
        start_y, start_x = self.get_index(start_x, start_y)

        # --- 局部游走阶段 ---
        # 截取中心 ±radius_path 区域
        y0, y1 = max(0, start_y - radius_path), min(height, start_y + radius_path + 1)
        x0, x1 = max(0, start_x - radius_path), min(width, start_x + radius_path + 1)
        local_temp_visit = temp_visit[y0:y1, x0:x1].copy()
        local_nav_matrix = nav_matrix[y0:y1, x0:x1].copy()

        # 调用局部规划函数
        route_local, updated_local_temp_visit = self.plan_local_route(
            start_x=start_x - x0,
            start_y=start_y - y0,
            temp_visit=local_temp_visit,
            nav_matrix=local_nav_matrix,
            radius_min=radius_min,
            radius_max=radius_max,
            max_steps=max_steps_local,
            angle_thresh_deg=angle_thresh_deg
        )

        # 将局部更新反映回全局 temp_visit
        temp_visit[y0:y1, x0:x1] = updated_local_temp_visit

        # 映射回全局坐标
        route_local_global = [(y + y0, x + x0) for y, x in route_local]

        # --- 全局扩展阶段 ---
        start_y_global, start_x_global = route_local_global[-1]
        route_global, temp_visit = self.plan_local_route(
            start_x=start_x_global,
            start_y=start_y_global,
            temp_visit=temp_visit,
            nav_matrix=nav_matrix,
            radius_min=radius_min,
            radius_max=radius_max,
            max_steps=max_steps_global,
            angle_thresh_deg=angle_thresh_deg
        )

        # 合并路径
        route = route_local_global + route_global[1:]  # 避免重复起点

        # 螺旋优化
        start_y, start_x = route[0]
        route = self.refine_spiral_route(route, start_x, start_y, layer_step=10, min_dist=6)

        self.global_route = route

        # 统计覆盖情况
        changed_mask = (nav_matrix == True) & (temp_visit == False)
        changed_count = np.count_nonzero(changed_mask)
        total_true = np.count_nonzero(nav_matrix)
        coverage_ratio = changed_count / total_true if total_true > 0 else 0.0
        print(f"规划中共访问 {changed_count} / {total_true} 个可行区域，覆盖率: {coverage_ratio*100:.2f}%")

        return route
    

    def grid_sample_points(self, matrix, grid_h=6, grid_w=6, threshold=0.8, safe_radius=1):
        """
        将矩阵按 grid_h x grid_w 网格化，每个网格挑选一个安全点作为采样点。
        
        参数：
            matrix : np.array(bool)，要采样的矩阵
            grid_h, grid_w : int，每个网格的高度和宽度
            threshold : float，网格中 True 占比阈值
            safe_radius : int，候选点周围 safe_radius 范围内必须全部为 True

        返回：
            samples : np.array，形状 (N,2)，每行是 (y,x) 坐标
        """
        h, w = matrix.shape
        samples = []

        for y0 in range(0, h, grid_h):
            y1 = min(y0 + grid_h, h)
            for x0 in range(0, w, grid_w):
                x1 = min(x0 + grid_w, w)
                sub = matrix[y0:y1, x0:x1]

                            # ✅ threshold == 0：随机挑选 sub 中的 True 点
                if threshold == 0:
                    true_points = np.argwhere(sub)
                    if len(true_points) > 0:
                        yy_sub, xx_sub = random.choice(true_points)
                        samples.append([y0 + yy_sub, x0 + xx_sub])
                    continue
                # 网格中 True 占比不足，跳过
                if np.mean(sub) < threshold:
                    continue

                # 收集当前网格内所有符合 safe_radius 条件的候选点
                candidates = []
                for yy in range(y0, y1):
                    for xx in range(x0, x1):
                        yy0, yy1 = max(0, yy - safe_radius), min(h, yy + safe_radius + 1)
                        xx0, xx1 = max(0, xx - safe_radius), min(w, xx + safe_radius + 1)
                        if np.all(matrix[yy0:yy1, xx0:xx1]):
                            candidates.append([yy, xx])

                # 如果有候选点，随机选择一个加入 samples
                if candidates:
                    chosen = candidates[np.random.randint(len(candidates))]
                    samples.append(chosen)

        return np.array(samples, dtype=int)

    def mark_navmatrix_from_samples(self, nav_matrix, samples, mark_radius=3):
        """
        根据采样点，更新 nav_matrix，把每个采样点周围 ±mark_radius 置为 False
        
        参数：
            nav_matrix : np.array(bool)，导航矩阵
            samples : np.array，(N,2) 的采样点列表
            mark_radius : int，标记半径
        返回：
            nav_matrix : 更新后的矩阵
        """
        h, w = nav_matrix.shape
        for y, x in samples:
            y0 = max(0, y - mark_radius)
            y1 = min(h, y + mark_radius + 1)
            x0 = max(0, x - mark_radius)
            x1 = min(w, x + mark_radius + 1)
            nav_matrix[y0:y1, x0:x1] = False
        return nav_matrix

    def update_route_display(self, route):
        if not hasattr(self, "im1"): return
        route_arr = np.array(route)
        for line in getattr(self, "route_lines", []):
            line.remove()
        self.route_lines = []
        line1, = self.ax1.plot(route_arr[:,1], route_arr[:,0], 'r-', lw=2)
        line2, = self.ax2.plot(route_arr[:,1], route_arr[:,0], 'b-', lw=2)
        self.route_lines.extend([line1, line2])
        self.fig.canvas.draw()
        plt.pause(0.01)
    def plan_global_route_v4(self, start_x, start_y, matrix_type='primary',
                         radius_path=20, grid_size=(6,6), mark_radius=3):
        """
        v4 全局路径规划：覆盖式探索 + 局部+全局两阶段
        
        思路：
            1. 以起点 ±radius_path 区域为局部矩阵，网格化采样采样点
            2. 对 nav_matrix 标记局部采样点已访问区域
            3. 基于剩余 True 区域进行网格化采样，获取全局采样点
            4. 合并局部+全局采样点生成最终 global_route
        """
        visrat=self.count_true_in_false_area(True)
        if visrat<self.vist_maxtrixPerPrimary:
            ## 使用全局看50是正常的，假如没有的地方就占了很多，到时候适当调整即可
            ## 其实也一定意味着走完附近，没有合适的点了（存在+不出现的地方）
            ## 除非不出现的地方已经占有50！
            threshold=0   ## 预防点数过少
            use_shortest_path = False
        elif visrat<0.88:
            threshold=0.3  # 已探索多 → 稀疏采样
            use_shortest_path = True
        else:
            threshold=0  # 已探索多 剩下小数稀疏点
            use_shortest_path = True
        # 获取原始矩阵
        nav_matrix = self.get_navigation_matrix(matrix_type=matrix_type)
        height, width = nav_matrix.shape
        temp_visit = nav_matrix.copy()

        # 起点索引
        start_y, start_x = self.get_index(start_x, start_y)

        # --- 局部采样阶段 ---
        y0, y1 = max(0, start_y - radius_path), min(height, start_y + radius_path + 1)
        x0, x1 = max(0, start_x - radius_path), min(width, start_x + radius_path + 1)
        local_nav = temp_visit[y0:y1, x0:x1].copy()

        # 局部网格化采样
        local_samples = self.grid_sample_points(local_nav, grid_h=grid_size[0], grid_w=grid_size[1],threshold=threshold)
        # 转换为全局坐标
        if len(local_samples)>0:
            local_samples[:,0] += y0
            local_samples[:,1] += x0

            # route1 = self.refine_spiral_route(list(local_samples), start_x, start_y, layer_step=10, min_dist=6)

            # 标记 nav_matrix
            temp_visit = self.mark_navmatrix_from_samples(temp_visit, local_samples, mark_radius=mark_radius)

        # --- 全局采样阶段 ---
        global_samples = self.grid_sample_points(temp_visit, grid_h=grid_size[0], grid_w=grid_size[1],threshold=threshold)
        # 标记 nav_matrix
        temp_visit = self.mark_navmatrix_from_samples(temp_visit, global_samples, mark_radius=mark_radius)
        # route2 = self.refine_spiral_route(list(global_samples), route1[-1][1], route1[-1][0], layer_step=10, min_dist=6)

        # 合并局部+全局采样点
        templist=[]
        if local_samples.size>0:
            templist.extend(local_samples)
        if global_samples.size>0:
            templist.extend(global_samples)
        if len(templist)>0:
            all_samples = np.vstack(templist)
        else:
            print('没有路径')
            return 
        if use_shortest_path:
            self.global_route=self.refine_shortest_route(all_samples,start_x, start_y)

        else:
            self.global_route=self.refine_spiral_routev1(all_samples,start_x, start_y)
        
        if self.DisplayFlag:
            self.update_route_display(self.global_route)
        # self.global_route=self.greedy_route(all_samples,start_x, start_y)
        # self.global_route=self.snake_route(all_samples,start_x, start_y)

        

        # # 保存路径
        # self.global_route = [tuple(p) for p in all_samples]
        # self.global_route=route1+route2



        ## 画图           

        # temp_visit_rout = self.mark_navmatrix_from_samples(nav_matrix.copy(), self.global_route, mark_radius=mark_radius)
     
        # fig, axes = plt.subplots(2, 2, figsize=(12, 12))

        # # 1. 原始 nav_matrix
        # axes[0,0].imshow(nav_matrix, cmap='Greys', origin='lower')
        # axes[0,0].set_title('nav_matrix True部分')

        # # 2. all_samples + temp_visit
        # axes[0,1].imshow(temp_visit, cmap='Greys', origin='lower')
        # if len(all_samples) > 0:
        #     axes[0,1].scatter(all_samples[:,1], all_samples[:,0], color='red', s=30)
        # axes[0,1].set_title('all_samples + temp_visit')

        # # 3. self.global_route + temp_visit_rout
        # axes[1,0].imshow(temp_visit_rout, cmap='Greys', origin='lower')
        # if len(self.global_route) > 0:
        #     route_arr = np.array(self.global_route)
        #     axes[1,0].plot(route_arr[:,1], route_arr[:,0], color='blue', linewidth=2, marker='o', markersize=4)
        # axes[1,0].set_title('global_route + temp_visit_rout')

        # # 4. overlay对比
        # axes[1,1].imshow(nav_matrix, cmap='Greys', origin='lower', alpha=0.3)
        # if len(all_samples) > 0:
        #     axes[1,1].scatter(all_samples[:,1], all_samples[:,0], color='red', s=30, label='samples')
        # if len(self.global_route) > 0:
        #     axes[1,1].plot(route_arr[:,1], route_arr[:,0], color='blue', linewidth=2, marker='o', markersize=4, label='route')
        # axes[1,1].set_title('overlay: nav_matrix + samples + route')
        # axes[1,1].legend()

        # plt.tight_layout()
        # plt.show()
        return self.global_route

    def snake_route(self, all_samples, start_x, start_y, layer_step=10, min_dist=6):
        """
        蛇形走法（Zig-Zag / Snake Order）生成路径。
        输入参数保持和 greedy_route 一致。
        
        参数:
            all_samples : np.array, shape (N,2), (y,x) 坐标
            start_x, start_y : int, 起点坐标
            layer_step : 保留参数，兼容接口
            min_dist : float，最小距离过滤
        
        返回:
            route : list[(y,x)] 蛇形路径
        """
        if len(all_samples) == 0:
            return []

        points = np.array(all_samples)
        route = []

        # 1️⃣ 先按照 Y 坐标分行
        unique_ys = np.unique(points[:,0])
        start_y_idx = np.argmin(np.abs(unique_ys - start_y))
        unique_ys = np.concatenate([unique_ys[start_y_idx:], unique_ys[:start_y_idx]])

        for i, y in enumerate(unique_ys):
            row_pts = points[points[:,0] == y]

            # 按 X 排序，偶数行左->右，奇数行右->左
            if i % 2 == 0:
                row_pts = row_pts[np.argsort(row_pts[:,1])]
            else:
                row_pts = row_pts[np.argsort(-row_pts[:,1])]

            # min_dist 过滤
            filtered_row = []
            for pt in row_pts:
                if len(filtered_row) == 0:
                    filtered_row.append(pt)
                else:
                    dist = np.linalg.norm(pt - filtered_row[-1])
                    if dist >= min_dist:
                        filtered_row.append(pt)
            route.extend([tuple(pt) for pt in filtered_row])

        return route
    def greedy_route(self, all_samples, start_x, start_y, layer_step=10, min_dist=6):
        """
        使用贪心最近邻策略生成近似最短路径。
        额外逻辑：
            - 只选择距离 >= min_dist 的点
            - 所有距离 < min_dist/2 的点视为“太近”，直接标记为已访问

        参数:
            all_samples : np.array, shape (N,2), (y,x) 坐标
            start_x, start_y : int, 起点坐标
            layer_step : 保留参数
            min_dist : float，相邻点最小距离

        返回:
            route : list[(y,x)] 路径点序列
        """
        if len(all_samples) == 0:
            return []

        points = np.array(all_samples)
        visited = np.zeros(len(points), dtype=bool)
        current = np.array([start_y, start_x])
        route = [tuple(current)]

        tree = cKDTree(points)

        while not np.all(visited):
            # 仅保留未访问点的索引
            unvisited_idx = np.where(~visited)[0]
            if len(unvisited_idx) == 0:
                break

            # 查询当前点到所有未访问点的距离
            dists = np.linalg.norm(points[unvisited_idx] - current, axis=1)
            sorted_idx = np.argsort(dists)
            sorted_unvisited = unvisited_idx[sorted_idx]

            next_idx = None
            for idx in sorted_unvisited:
                dist = np.linalg.norm(points[idx] - current)
                if dist >= min_dist:
                    next_idx = idx
                    break

            # 如果找不到符合 min_dist 的点，就结束
            if next_idx is None:
                break

            # 标记过近的点为已访问（密集区域过滤）
            too_close = unvisited_idx[dists < (min_dist / 2)]
            visited[too_close] = True

            # 移动到下一个点
            next_point = points[next_idx]
            visited[next_idx] = True
            route.append(tuple(next_point))
            current = next_point

        return route


    def refine_shortest_route(self, all_samples, start_x, start_y):
        """
        使用最近邻策略连接所有采样点，形成近似最短路径。
        格式与 refine_spiral_routev1 一致。

        参数:
            all_samples : np.array, shape (N,2), (y,x)
            start_x, start_y : int, 起点坐标

        返回:
            route : list[(y,x)]
        """
        if len(all_samples) == 0:
            return []

        all_samples = np.array(all_samples)
        current = np.array([start_y, start_x])

        remaining = all_samples.copy()
        route = []

        from scipy.spatial import cKDTree

        # 使用 cKDTree 加速最近邻搜索
        while len(remaining) > 0:
            tree = cKDTree(remaining)
            dist, idx = tree.query(current, k=1)
            next_point = remaining[idx]
            route.append(tuple(next_point))
            current = next_point
            remaining = np.delete(remaining, idx, axis=0)

        return route
    def refine_spiral_routev1(self,all_samples, start_x, start_y, layer_step=10, min_dist=6):
        """
        根据起点对采样点进行螺旋排序，尽量不走回头路。

        参数:
            all_samples : np.array, shape (N,2), (y,x) 坐标
            start_x, start_y : int, 起点坐标
            layer_step : int, 每层半径间隔
            min_dist : float, 相邻点最小距离

        返回:
            route : list[(y,x)] 排序后的螺旋路径
        """
        if len(all_samples) == 0:
            return []

        all_samples = np.array(all_samples)
        start_point = np.array([start_y, start_x])

        # 计算相对起点距离
        rel_vecs = all_samples - start_point
        dists = np.linalg.norm(rel_vecs, axis=1)

        # 分层
        layers = (dists // layer_step).astype(int)
        unique_layers = np.unique(layers)

        route = []

        # 对每一层进行处理
        for layer in unique_layers:
            mask = layers == layer
            candidates = all_samples[mask]
            if len(candidates) == 0:
                continue

            # 对当前层按极角排序 (保证螺旋顺序)
            angles = np.arctan2(candidates[:,0]-start_y, candidates[:,1]-start_x)
            sort_idx = np.argsort(angles)
            candidates = candidates[sort_idx]

            # 向量化剔除过近点
            selected = []
            for pt in candidates:
                if len(selected) == 0:
                    selected.append(pt)
                    continue
                arr = np.array(selected)
                dist_to_selected = np.linalg.norm(arr - pt, axis=1)
                if np.all(dist_to_selected >= min_dist):
                    selected.append(pt)

            route.extend(selected)

        return [tuple(pt) for pt in route]

    def avoid_wall_direction(self, start_x, start_y, end_x, end_y,
                            matrix_type='primary', search_radius=10, min_dist=4, max_angle_deg=60):
        """
        小范围避墙方向修正：
        在 start -> end 方向上若有障碍，寻找一个相近方向的替代终点。

        参数:
            start_x, start_y : 起点坐标（逻辑坐标）
            end_x, end_y : 原始目标点（逻辑坐标）
            matrix_type : 导航矩阵类型 ('primary' 或 'secondary')
            search_radius : 搜索半径（在终点附近）
            min_dist : 距离过近则不修正
            max_angle_deg : 最大允许方向偏差角度

        返回:
            (corrected_x, corrected_y) : 修正后的逻辑坐标
        """
        import numpy as np

        # 转换为矩阵索引坐标
        start_y, start_x = self.get_index(start_x, start_y)
        end_y, end_x = self.get_index(end_x, end_y)

        # 若距离太近，不修正
        dist = np.hypot(end_x - start_x, end_y - start_y)
        if dist < min_dist:
            return self.get_coordinates(end_y, end_x)

        # 获取导航矩阵
        nav_matrix = self.get_navigation_matrix(matrix_type=matrix_type)
        h, w = nav_matrix.shape
        end_y = max(0, min(h - 1, end_y))
        end_x = max(0, min(w - 1, end_x))
        # 如果终点是障碍，则搜索附近区域
        if not nav_matrix[end_y, end_x]:
            y0, y1 = max(0, end_y - search_radius), min(h, end_y + search_radius + 1)
            x0, x1 = max(0, end_x - search_radius), min(w, end_x + search_radius + 1)
            candidates = np.argwhere(nav_matrix[y0:y1, x0:x1])

            # fallback：如果无候选，则使用 roadmap
            if len(candidates) == 0:
                roadmap = self.primary_raodmap.copy() if matrix_type == 'primary' else self.secondary_raodmap.copy()
                candidates = np.argwhere(roadmap[y0:y1, x0:x1])

            if len(candidates) == 0:
                # 实在没法修正
                return self.get_coordinates(end_y, end_x)

            # 转换为全局索引
            candidates[:, 0] += y0
            candidates[:, 1] += x0


            # ✅ 局部一致性过滤：要求附近 ±2 区域都为 True
            good_candidates = []
            for (cy, cx) in candidates:
                y0c, y1c = max(0, cy - 2), min(h, cy + 3)
                x0c, x1c = max(0, cx - 2), min(w, cx + 3)
                sub_region = nav_matrix[y0c:y1c, x0c:x1c]
                if np.all(sub_region):  # 全为 True 才保留
                    good_candidates.append((cy, cx))
            candidates = np.array(good_candidates)

            if len(candidates) == 0:
                # 如果没有符合条件的“安全”点，就放宽条件（只要求中心点 True）
                candidates = np.argwhere(nav_matrix[y0:y1, x0:x1])
                candidates[:, 0] += y0
                candidates[:, 1] += x0
            # 放宽后如果还是空，则直接返回原终点
            if len(candidates) == 0:
                return self.get_coordinates(end_y, end_x)
            # 原始方向
            dir_orig = np.array([end_y - start_y, end_x - start_x], dtype=float)
            dir_orig /= np.linalg.norm(dir_orig) + 1e-8

            # 计算角度差
            rel_vecs = candidates - np.array([start_y, start_x])
            rel_vecs_norm = rel_vecs / (np.linalg.norm(rel_vecs, axis=1, keepdims=True) + 1e-8)
            dots = np.clip(rel_vecs_norm @ dir_orig, -1.0, 1.0)
            angles = np.degrees(np.arccos(dots))

            # 按角度筛选（偏离太大的不要）
            mask = angles < max_angle_deg
            if np.any(mask):
                candidates = candidates[mask]
                angles = angles[mask]
                rel_vecs = rel_vecs[mask]

            # 计算距离 + 角度的综合得分
            dists = np.linalg.norm(rel_vecs, axis=1)
            score = dists + 0.5 * angles  # 角度权重0.5，可调
            idx = np.argmin(score)

            # 取最佳候选点
            rand_y, rand_x = candidates[idx]

            # ✅ 转回逻辑坐标
            return self.get_coordinates(rand_y, rand_x)

        # 否则，原目标点可行，不修正
        return self.get_coordinates(end_y, end_x)

    def refine_spiral_route(self, route, start_x, start_y, layer_step=10, min_dist=6):
        """
        route: list of (y, x)
        start_x, start_y: 起点
        layer_step: 每一层的半径递增
        min_dist: 相邻点距离小于该值则去掉其中一个
        返回: 螺旋优化后的路径
        """
        if not route:
            return []

        route = np.array(route)
        # 计算每个点到起点的距离
        dists = np.hypot(route[:, 1] - start_x, route[:, 0] - start_y)

        # 根据距离分层
        max_dist = np.max(dists)
        layers = np.arange(layer_step, max_dist + layer_step, layer_step)

        refined_route = []
        for i, r in enumerate(layers):
            # 当前层所有点
            if i == 0:
                mask = dists <= r
            else:
                mask = (dists > layers[i-1]) & (dists <= r)
            layer_points = route[mask]

            if len(layer_points) == 0:
                continue

            # 对层内点排序：角度从小到大，形成螺旋顺序
            angles = np.arctan2(layer_points[:,0]-start_y, layer_points[:,1]-start_x)
            idx_sort = np.argsort(angles)
            layer_points = layer_points[idx_sort]

            # 去除相邻点距离小于 min_dist 的重复点
            keep = [layer_points[0]]
            for pt in layer_points[1:]:
                if np.linalg.norm(pt - keep[-1]) >= min_dist:
                    keep.append(pt)
            refined_route.extend(keep)

        return refined_route
    def pop_next_route_point(self):
        """
        从 self.global_route 中取出第一个点，并移除它。
        返回:
            (y, x) : 下一个点
            如果 self.global_route 为空，返回 None
        """
        if not hasattr(self, 'global_route') or len(self.global_route) == 0:
            return None,None
        ## old
        # next_point = self.global_route.pop(0)
        # tarx,tary=self.get_coordinates(next_point[0], next_point[1])
        ## new
        next_point = None

        for _ in range(20):  # 最多尝试 20 次
            if not self.global_route:
                break  # 没有点可取了
            
            candidate = self.global_route.pop(0)
            y, x = candidate  # 注意 y, x 顺序

            if not self.vist_maxtrix[y, x]:  # 未访问的点
                next_point = candidate
                break
            else:
                print('去过了')

        # 判断是否找到合适点
        if next_point is None:
            print("⚠️ 20次内未找到未访问的点，还是选择20次之后的")
            if (self.global_route)>0:
                next_point = self.global_route.pop(0)
        if next_point is not None:
            tarx, tary = self.get_coordinates(next_point[0], next_point[1])
            return tarx,tary
        else:
            None,None
    def plot_map_with_route(self, figsize=(8, 8)):
        """
        可视化当前地图：
        - vist_maxtrix: 已访问区域
        - primary_raodmap: 可走区域
        - global_route: 规划路径

        参数:
            figsize: 图像大小
        """
        if self.primary_raodmap is None or self.vist_maxtrix is None:
            print("primary_raodmap 或 vist_maxtrix 未初始化")
            return

        # ------------------- 创建底图 -------------------
        # 可走区域 False->不可走, True->可走
        road_map_display = np.zeros_like(self.primary_raodmap, dtype=int)
        road_map_display[self.primary_raodmap] = 1  # 可走区域标记为 1

        # 已访问区域覆盖
        visited_display = np.zeros_like(self.vist_maxtrix, dtype=int)
        visited_display[self.vist_maxtrix] = 2  # 已访问区域标记为 2

        # 合并显示：0-不可走, 1-可走, 2-已访问
        display_matrix = np.maximum(road_map_display, visited_display)

        # ------------------- 绘制 -------------------
        cmap = ListedColormap(['gray', 'lightgreen', 'orange'])  # 0-不可走, 1-可走, 2-已访问
        bounds = [0, 0.5, 1.5, 2.5]
        norm = BoundaryNorm(bounds, cmap.N)

        plt.figure(figsize=figsize)
        plt.imshow(display_matrix, cmap=cmap, norm=norm)
        plt.title("Map Visualization: vist_maxtrix, primary_raodmap, global_route")
        plt.xlabel("X")
        plt.ylabel("Y")

        # ------------------- 绘制 global_route -------------------
        if hasattr(self, 'global_route') and len(self.global_route) > 1:
            route_y, route_x = zip(*self.global_route)
            plt.plot(route_x, route_y, color='red', linewidth=1.5, label='Global Route')
            plt.scatter(route_x[0], route_y[0], color='blue', s=50, label='Start')
            plt.scatter(route_x[-1], route_y[-1], color='black', s=50, label='End')

        plt.legend()
        plt.show()
    def plot_mapprimary_channels(self, figsize=(18, 4)):
        """
        可视化 mapprimary_matrix 的 0 到 4 通道，每个通道使用直观颜色。
        第4通道中 0 和 100 的值会被隐藏。
        
        通道说明：
        0 -> 主类观测整体出现过（ever_seen）
        1 -> 探索过（explored）
        2 -> 当前存在（current_exist）
        3 -> 访问时间 / 不可达标记（visit_time / inaccessible）
        4 -> scan_count（扫描次数，用于动态收敛）
        
        参数:
            figsize: 图像大小 (宽, 高)
        """
        if self.mapprimary_matrix is None:
            print("mapprimary_matrix 未初始化")
            return

        n_channels = self.mapprimary_matrix.shape[2]
        fig, axes = plt.subplots(1, n_channels, figsize=figsize)

        cmap_list = [
            'Greys',       # 0: ever_seen
            'Blues',       # 1: explored
            'Oranges',     # 2: current_exist
            'Purples',     # 3: visit_time / inaccessible
            'Reds'         # 4: scan_count
        ]

        title_list = [
            "0: 主类观测整体出现过 (ever_seen)",
            "1: 探索过 (explored)",
            "2: 当前存在 (current_exist)",
            "3: 访问时间 / 不可达 (visit_time / inaccessible)",
            "4: 扫描次数 (scan_count)"
        ]

        for ch in range(n_channels):
            ax = axes[ch]
            channel_data = self.mapprimary_matrix[:, :, ch]

            # 第4通道掩盖 0 和 100
                   # 第0通道二值显示
            if ch == 0:

                channel_data_bin = (channel_data != 0).astype(int)
                im = ax.imshow(channel_data_bin, origin='upper', cmap=cmap_list[0])
            # 第4通道掩盖 0 和 100
            elif ch == 4:
                # channel_data = np.ma.masked_where((channel_data == 0) | (channel_data == 100), channel_data)
                # channel_data = np.ma.masked_where((channel_data == 0) | (channel_data > self.scan_count_Ok), channel_data)
                channel_data = np.ma.masked_where( (channel_data > self.scan_count_Ok), channel_data)
                im = ax.imshow(channel_data, origin='upper', cmap=cmap_list[4])
            # 其他通道
            else:
                im = ax.imshow(channel_data, origin='upper', cmap=cmap_list[ch])
            # im = ax.imshow(channel_data, origin='upper', cmap=cmap_list[ch])
            ax.set_title(title_list[ch], fontsize=10)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()
            
    def plot_mapprimary_overlay(self):
        """显示通道0、3、叠加图、以及 ch0≠0 且 ch3==-1 的点 (使用 subplot)"""
        if self.mapprimary_matrix is None:
            print("mapprimary_matrix 未初始化")
            return

        ch0 = self.mapprimary_matrix[:, :, 0]
        ch3 = self.mapprimary_matrix[:, :, 3]

        # 创建四个子图
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # ① 通道 0
        ax = axes[0]
        im0 = ax.imshow((ch0 != 0).astype(int), origin='upper', cmap='Greys')
        ax.set_title("通道 0: ever_seen", fontsize=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)

        # ② 通道 3
        ax = axes[1]
        im3 = ax.imshow(ch3, origin='upper', cmap='Purples')
        ax.set_title("通道 3: visit_time / inaccessible", fontsize=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04)

        # ③ 合并图 (ch0 + ch3)
        ax = axes[2]
        im_mix = ax.imshow(ch3, origin='upper', cmap='Purples')
        ys, xs = np.nonzero(ch0)
        ax.scatter(xs, ys, color='red', s=10, alpha=0.8, label='ever_seen ≠ 0')
        ax.set_title("通道 0 + 通道 3 (叠加)", fontsize=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend(loc='upper right', fontsize=8)
        fig.colorbar(im_mix, ax=ax, fraction=0.046, pad=0.04)

        # ④ ch0≠0 且 ch3==-1 的点（留白背景，仅红点）
        ax = axes[3]
        mask = (ch0 != 0) & (ch3 == -1)
        ys, xs = np.nonzero(mask)
        ax.set_facecolor('white')
        if len(xs) > 0:
            ax.scatter(xs, ys, color='red', s=20, label='ch0≠0 & ch3==-1')
        else:
            ax.text(0.5, 0.5, "无符合条件的点", ha='center', va='center',
                    fontsize=12, color='gray', transform=ax.transAxes)
        ax.set_title("ch0≠0 且 ch3==-1 的点", fontsize=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend(loc='upper right', fontsize=8)

        plt.tight_layout()
        plt.show()
    def count_true_in_false_area(self,ALLF=False):
        """
        统计 self.vist_maxtrix_Or 为 False 的区域中，
        self.vist_maxtrix 为 True 的数量和比例。
        
        返回:
            true_count : int, True 的数量
            ratio : float, 占比（0~1）
        """
        if ALLF:
            ## 看整体，不然分母过小！！
            true_count = np.count_nonzero(self.vist_maxtrix)
            total_count = self.width*self.height
        else:
            mask = self.vist_maxtrix_Or == False
            # mask = self.primary_raodmap == False
            true_count = np.count_nonzero(self.vist_maxtrix[mask])
            total_count = np.count_nonzero(mask)
        ratio = true_count / total_count if total_count > 0 else 0.0
        # print(f"数量: {true_count}, 占比: {ratio*100:.2f}%")
        return  ratio
    def make_center_true_matrix(self):
        """
        创建与 vist_maxtrix_Or 同尺寸的矩阵，
        但将中心 30×30 区域全部设为 True。
        
        返回:
            mask_center : bool矩阵
        """
        H, W = self.vist_maxtrix_Or.shape

        # 创建全 False 的矩阵
        mask_center = self.vist_maxtrix_Or.copy()

        # 计算中心 30×30 区域
        size = 30
        start_y = (H - size) // 2
        start_x = (W - size) // 2
        end_y = start_y + size
        end_x = start_x + size

        # 设置中心区域为 True
        mask_center[start_y:end_y, start_x:end_x] = True
        true_count = np.count_nonzero(mask_center)
        true_count=true_count
        self.vist_maxtrixPerPrimary=true_count/(H*W)+random.uniform(0.05,0.1)


        # print("True 数量:", self.vist_maxtrixPerPrimary)


# # # 示例用法

