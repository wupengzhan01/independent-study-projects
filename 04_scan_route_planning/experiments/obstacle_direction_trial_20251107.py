"""Candidate endpoint selection by neighborhood, angle and distance."""
import numpy as np
from .route_adapter import RouteAdapter

class ObstacleDirectionTrial(RouteAdapter):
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
                roadmap = self.primary_roadmap.copy() if matrix_type == 'primary' else self.secondary_roadmap.copy()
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


