"""Random ring-step search with smoothing and fallback to nearby valid cells."""
import numpy as np
import math
import random
from mymap import MyMap

class RingStepTrial(MyMap):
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


