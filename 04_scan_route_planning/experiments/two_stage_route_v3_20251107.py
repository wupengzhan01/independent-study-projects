"""Local-window exploration followed by global exploration and radial ordering."""
import numpy as np
from .route_adapter import RouteAdapter

class TwoStageRouteTrial(RouteAdapter):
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


