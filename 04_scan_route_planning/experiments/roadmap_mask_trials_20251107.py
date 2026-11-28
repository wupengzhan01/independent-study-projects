"""Alternative observation-to-eligibility rules, including the v0/v1 branches."""
import numpy as np
from .observation_state_20240914 import ObservationState

class RoadmapMaskTrials(ObservationState):
    def __init__(self, width=101, height=101):
        # The eligibility rules use five observation channels.
        super().__init__(width, height)
        self.primary_map = np.zeros((height, width, 5), dtype=float)
        self.secondary_map = np.zeros_like(self.primary_map)
        self.primary_roadmap = None
        self.secondary_roadmap = None
        self.scan_count_Ok = 3
        self.vist_maxtrix_Or = np.zeros((height, width), dtype=bool)

    def generate_roadmap(self, matrix_type='primary', apply_center_mask=False):
        """
        生成主类观测或次类观测可走矩阵，并更新第3通道标记不可走位置。
        
        参数：
            matrix_type: 'primary' 或 'secondary'
            apply_center_mask: 是否对中心区域 ±3 范围做特殊处理（主类观测需要，次类观测不需要）
        """
        if matrix_type == 'primary':
            matrix = self.primary_map
            road_map = self.primary_roadmap
        elif matrix_type == 'secondary':
            matrix = self.secondary_map
            road_map = self.secondary_roadmap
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
            self.primary_roadmap = road_map
        else:
            self.secondary_roadmap = road_map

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
            self.primary_eligible_count = walkable_count
        elif matrix_type == 'secondary':
            self.secondary_eligible_count = walkable_count

    def roadmapCreatv1(self):
        """
        生成主类观测和次类观测的可走地图（roadmap），并更新 primary_map / secondary_map 第3通道不可走标记。
        
        主类观测：apply_center_mask=True，会对中心 ±3 区域特殊处理
        次类观测：apply_center_mask=False
        同时统计各自可走格子数量 primary_eligible_count / secondary_eligible_count
        """
        ## roadmap实际上是只存在主类观测或者次类观测的资源分布图
        # ------------------- 主类观测 roadmap -------------------
        self.generate_roadmap(matrix_type='primary', apply_center_mask=True)

        # ------------------- 次类观测 roadmap -------------------
        self.generate_roadmap(matrix_type='secondary', apply_center_mask=False)

    def roadmapCreatv0(self):
        # 假设 access_matrix 是一个 2D numpy 数组
        access_matrix = self.primary_map[:, :, 0].copy()  # 取出第三个通道的矩阵
        # 找出非零元素的位置（即主类观测曾经出现过的格子）
        nonzero_mask = access_matrix != 0

        # 在 primary_map 的第 4 通道（scan_count）对应位置赋值
        self.primary_map[:, :, 4][nonzero_mask] = self.scan_count_Ok * 2

        # 初始化全为 True 的布尔地图
        self.primary_roadmap = np.ones((self.height, self.width), dtype=bool)
        self.secondary_roadmap = np.ones((self.height, self.width), dtype=bool)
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
            self.primary_roadmap[zero_coords] = False
            
            self.primary_map[:, :, 3][~self.primary_roadmap] = -1

    def roadmapCreat(self):
        # self.roadmapCreatv0()   ## 版本0
        self.roadmapCreatv1()


