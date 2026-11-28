"""Early uniform exploration and recorded-target / weighted-count selection."""
import numpy as np
import time
from .observation_state_20240914 import ObservationState

class CandidateSelection(ObservationState):
    def __init__(self, width=101, height=101):
        super().__init__(width, height)
        self.primary_record = np.zeros((height, width), dtype=bool)
        self.secondary_record = np.zeros((height, width), dtype=bool)

    def get_coordinates(self, index_y, index_x):
        # 计算 x 和 y 坐标
        y = (self.height // 2) - index_y  # 反转纵坐标偏移
        x = index_x - (self.width // 2)    # 横坐标偏移
        
        return x, y

    def update_record_matrix(self, x, y, matrix_type='primary',OkF=True):
        # OkF--True 有
        # False -- 没有
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            if matrix_type == 'primary':
                self.primary_record[index_y][index_x] = OkF
            elif matrix_type == 'secondary':
                self.secondary_record[index_y][index_x] = OkF  
            else:
                print("无效的矩阵类型")
        else:
            print(f"坐标 ({x}, {y}) 超出范围")

    def select_coordinate(self,x, y,matrix_type='primary'):
        """根据给定的 (x, y) 和 access_matrix、map_matrix 选择一个坐标"""
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.primary_access
            map_matrix=self.primary_map
            record_matrix=self.primary_record
        elif matrix_type == 'secondary':
            access_matrix=self.secondary_access
            map_matrix=self.secondary_map
            record_matrix=self.secondary_record
        # 确保输入坐标是有效的
        if x < 0 or y < 0 or x >= access_matrix.shape[0] or y >= access_matrix.shape[1]:
            raise ValueError("Invalid coordinates (x, y).")

        # 提取零的 access_matrix 的坐标
        zero_indices = np.argwhere(access_matrix == 0)

        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        # 检查这些可访问位置中是否存在真值
        valid_true_indices = zero_indices[record_matrix[zero_indices[:, 0], zero_indices[:, 1]]]

        if len(valid_true_indices) > 0:
            print('有真值')
            # 有真值，计算与 (x, y) 的距离
            valid_coordinates = [self.get_coordinates(idx[0], idx[1]) for idx in valid_true_indices]
            distances = np.sqrt([(coord[0] - x) ** 2 + (coord[1] - y) ** 2 for coord in valid_coordinates])
            
            # 找到最近的坐标并返回
            closest_index = np.argmin(distances)
            # ## 更新recordmatrix 感觉外部更新好点
            # self.update_record_matrix(self, valid_coordinates[closest_index], matrix_type,False)
            return valid_coordinates[closest_index]  # 直接返回最近的实际坐标
        else:
            print('没有真值')
            # 如果没有真值，则使用 NumPy 索引获取 map_matrix 中对应的值
            rows = zero_indices[:, 0]
            cols = zero_indices[:, 1]
            values = map_matrix[rows, cols]

            # 计算总和
            total_sum = np.sum(values)

            if total_sum == 0:
                # 如果总和为0，则等概率选择
                selected_index = np.random.choice(len(zero_indices))
            else:
                # 计算概率
                probabilities = values / total_sum

                # 根据概率挑选一个索引
                selected_index = np.random.choice(len(zero_indices), p=probabilities)

            # 返回选中的坐标（index_y, index_x）
            chosen_index_y, chosen_index_x = zero_indices[selected_index]

            # 调用 get_coordinates 将其转换回 (x, y)
            return self.get_coordinates(chosen_index_y, chosen_index_x)

    def select_coordinateeasy(self,matrix_type='primary'):
        self.update_access_matrix_matrix(int(time.time()))

        if matrix_type == 'primary':
            access_matrix=self.primary_access

        elif matrix_type == 'secondary':
            access_matrix=self.secondary_access

        zero_indices = np.argwhere(access_matrix == 0)

        # 如果没有零元素，执行等概率选择
        if len(zero_indices) == 0:
            print("No zero entries found in access_matrix. Using all indices.")
            rows, cols = np.indices(access_matrix.shape)
            zero_indices = np.column_stack((rows.ravel(), cols.ravel()))
        
        rows = zero_indices[:, 0]
        cols = zero_indices[:, 1]


        selected_index = np.random.choice(len(zero_indices))
      
        # 返回选中的坐标（index_y, index_x）
        chosen_index_y, chosen_index_x = zero_indices[selected_index]

        # 调用 get_coordinates 将其转换回 (x, y)
        return self.get_coordinates(chosen_index_y, chosen_index_x)


