"""Neighborhood visits, target-zone sampling and merged candidate caches."""
import numpy as np
import time
import random
from .candidate_selection_20240916 import CandidateSelection

class CandidateSelectionSept30(CandidateSelection):
    def __init__(self, width=101, height=101):
        super().__init__(width, height)
        self.offsets_n = 1
        self.generate_offsets()
        self.primaryTargets = []
        self.primaryTargetsGl = []
        self.secondaryTargets = []
        self.secondaryTargetsGL = []

    def generate_offsets(self):
        n=self.offsets_n
        self.offsets=[]
        for x in range(-n, n + 1):  # 从 -n 到 n
            for y in range(-n, n + 1):  # 从 -n 到 n
                self.offsets.append((x, y))

    def record_access_matrix_time(self, x, y, t, matrix_type='primary'):
        index_y, index_x = self.get_index(x, y)
        t = int(t)

        # 定义相对位置，包括中心点和周围
        offsets =self.offsets
        for dy, dx in offsets:
            new_y = index_y + dy
            new_x = index_x + dx
            
            if 0 <= new_y < self.height and 0 <= new_x < self.width:
                if matrix_type == 'primary':
                    self.primary_access[new_y][new_x] = t  # 在对应位置追加时间
                elif matrix_type == 'secondary':
                    self.secondary_access[new_y][new_x] = t

    def select_nearby_coordinate(self, tarx, tary, inx, iny, matrix_type='primary', search_radius=3):
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix = self.primary_access
        elif matrix_type == 'secondary':
            access_matrix = self.secondary_access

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
                else:
                    print('去除index')
        return filtered_tar

    def select_coordinate(self,x, y,matrix_type='primary'):
        """根据给定的 (x, y) 和 access_matrix、map_matrix 选择一个坐标"""
        self.update_access_matrix_matrix(int(time.time()))
        index_y, index_x = self.get_index(x, y)
        if matrix_type == 'primary':
            ## 主类观测浏览记录
            access_matrix=self.primary_access
            ## 全局主类观测
            map_matrix=self.primary_map
            ## 主类观测记录
            record_matrix=self.primary_record

            Tar1=self.primaryTargets
            Tar2=self.primaryTargetsGl
        elif matrix_type == 'secondary':
            access_matrix=self.secondary_access
            map_matrix=self.secondary_map
            record_matrix=self.secondary_record
            Tar1=self.secondaryTargets
            Tar2=self.secondaryTargetsGL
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
            # # 有真值，计算与 (x, y) 的距离
            # valid_coordinates = [self.get_coordinates(idx[0], idx[1]) for idx in valid_true_indices]
            # distances = np.sqrt([(coord[0] - x) ** 2 + (coord[1] - y) ** 2 for coord in valid_coordinates])
            
            # # 找到最近的坐标并返回
            # closest_index = np.argmin(distances)
            # # ## 更新recordmatrix 感觉外部更新好点
            # # self.update_record_matrix(self, valid_coordinates[closest_index], matrix_type,False)
            # return valid_coordinates[closest_index]  # 直接返回最近的实际坐标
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
            # print('没有真值')
            # # 如果没有真值，则使用 NumPy 索引获取 map_matrix 中对应的值
            # rows = zero_indices[:, 0]
            # cols = zero_indices[:, 1]
            # values = map_matrix[rows, cols]

            # # 计算总和
            # total_sum = np.sum(values)

            # if total_sum == 0:
            #     # 如果总和为0，则等概率选择
            #     selected_index = np.random.choice(len(zero_indices))
            # else:
            #     # 计算概率
            #     probabilities = values / total_sum

            #     # 根据概率挑选一个索引
            #     selected_index = np.random.choice(len(zero_indices), p=probabilities)

            # # 返回选中的坐标（index_y, index_x）
            # chosen_index_y, chosen_index_x = zero_indices[selected_index]
            # finalx,finaly=self.get_coordinates(chosen_index_y, chosen_index_x)
            # 调用 get_coordinates 将其转换回 (x, y)
        if matrix_type == 'primary':
            self.primaryTargets=Tar1
            self.primaryTargetsGl=Tar2
        elif matrix_type == 'secondary':
            self.secondaryTargets=Tar1
            self.secondaryTargetsGl=Tar2

        return finalx,finaly


