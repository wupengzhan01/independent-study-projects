"""Rectangular and radial candidate sampling with minimum separation."""
from collections import defaultdict
import random
import numpy as np
from .observation_state_20240914 import ObservationState

class SamplingTrials(ObservationState):
    wide_search = False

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


