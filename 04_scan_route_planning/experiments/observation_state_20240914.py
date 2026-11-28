"""Observation counts, event times, travel-time updates and access expiry."""
import numpy as np

class ObservationState:
    def __init__(self, width=101, height=101):
        self.width, self.height = width, height
        shape = (height, width)
        self.primary_map = np.zeros(shape, dtype=int)
        self.secondary_map = np.zeros(shape, dtype=int)
        self.primary_access = np.zeros(shape, dtype=float)
        self.secondary_access = np.zeros(shape, dtype=float)
        self.occurrence_times = [[] for _ in range(height * width)]
        self.walktime_matrix = np.zeros(shape)

    def get_index(self, x, y):
        x,y=int(x),int(y)
        index_x = x + (self.width // 2)  # 横坐标偏移
        index_y = (self.height // 2) - y  # 纵坐标偏移（反转）
        return index_y, index_x

    def mark_resource(self, x, y, matrix_type='primary'):
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            if matrix_type == 'primary':
                self.primary_map[index_y][index_x] += 1
            elif matrix_type == 'secondary':
                self.secondary_map[index_y][index_x] += 1  # 仅更新 secondary_map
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
            print(f"坐标 ({x}, {y}) 超出范围")\

    def update_access_matrix_matrix(self, current_time, threshold=20):
        time_check = current_time-self.primary_access 
        self.primary_access[time_check > threshold] = 0
        time_check = current_time-self.secondary_access 
        self.secondary_access[time_check > threshold] = 0

    def record_access_matrix_time(self, x, y, t, matrix_type='primary'):
        index_y, index_x = self.get_index(x, y)
        if 0 <= index_y < self.height and 0 <= index_x < self.width:
            if matrix_type == 'primary':
                self.primary_access[index_y][index_x] =  t # 在对应位置追加时间、
            elif matrix_type == 'secondary':
                self.secondary_access[index_y][index_x] =  t
        else:
            print(f"坐标 ({x}, {y}) 超出范围")

    def record_access_matrix_reset(self,matrix_type='primary'):
        if matrix_type == 'primary':

            self.primary_access = np.zeros((self.height, self.width), dtype=float) 
        elif matrix_type == 'secondary':
            self.secondary_access = np.zeros((self.height, self.width), dtype=float)  # 新增的访问时间矩阵  次类观测


