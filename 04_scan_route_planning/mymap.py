"""Map state, scan-stop selection and coverage planning on a numerical grid."""
import math
import random

import numpy as np


class MyMap:
    """Track observations and plan scan stops on a two-dimensional grid.

    Coordinates supplied to methods are (x, y), starting at the upper left.
    Routes returned by the planners contain (row, column) pairs.
    """

    def __init__(self, reachable, empty_scan_limit=3):
        reachable = np.asarray(reachable)
        if reachable.ndim != 2 or not all(reachable.shape):
            raise ValueError("reachable must be a nonempty two-dimensional grid")
        if empty_scan_limit < 0:
            raise ValueError("empty_scan_limit must be nonnegative")
        self.reachable = reachable.astype(bool, copy=True)
        self.height, self.width = self.reachable.shape
        self.scan_count = np.zeros(self.reachable.shape, dtype=np.int64)
        self.ever_detected = np.zeros(self.reachable.shape, dtype=bool)
        self.visited = np.zeros(self.reachable.shape, dtype=bool)
        self.empty_scan_limit = empty_scan_limit
        self.coverage_switch = 0.5
        self.global_route = []

    def get_index(self, x, y):
        if not (float(x).is_integer() and float(y).is_integer()):
            raise ValueError("start coordinates must be integers")
        x, y = int(x), int(y)
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("start coordinates fall outside the grid")
        return y, x

    def record_scan(self, scanned, detected):
        scanned = np.asarray(scanned, dtype=bool)
        detected = np.asarray(detected, dtype=bool)
        if scanned.shape != self.reachable.shape or detected.shape != scanned.shape:
            raise ValueError("observation masks must match the grid")
        if np.any(detected & ~scanned):
            raise ValueError("detections must lie inside the scanned mask")
        self.scan_count[scanned] += 1
        self.ever_detected |= detected
        self.visited |= scanned

    def reset_pass(self):
        self.visited.fill(False)

    def get_navigation_matrix(self, exclude_visited=True):
        repeatedly_empty = (
            ~self.ever_detected & (self.scan_count > self.empty_scan_limit)
        )
        navigation = self.reachable & ~repeatedly_empty
        if exclude_visited:
            navigation &= ~self.visited
        return navigation

    def count_true_in_false_area(self, update=False):
        eligible = self.get_navigation_matrix(exclude_visited=False)
        count = np.count_nonzero(eligible)
        return np.count_nonzero(eligible & self.visited) / count if count else 0.0

    def plan(self, x, y, method="grid", seed=42):
        start_y, start_x = self.get_index(x, y)
        if not self.reachable[start_y, start_x]:
            raise ValueError("the start must be reachable")
        if method not in {"grid", "heading", "coarse"}:
            raise ValueError("method must be grid, heading, or coarse")
        random.seed(seed)
        np.random.seed(seed)
        navigation = self.get_navigation_matrix()
        if not navigation.any():
            self.global_route = []
            return []
        if method == "heading":
            return self.plan_global_route_v2(x, y)
        if method == "coarse":
            grid_size = min(6, self.height, self.width)
            return self.plan_global_route(x, y, grid_size=grid_size)
        return self.plan_global_route_v4(x, y)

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

    def plan_global_route(self, start_x, start_y, grid_size=6, step_min=6, step_max=18, top_n=16, angle_thresh_deg=60):
            """
            基于 nav_matrix 和 visited，规划一条尽可能遍历全局的路径（向量化选取下一个网格）。

            参数:
                start_x, start_y: 起点坐标
                输入采用通用扫描矩阵
                grid_size: 网格大小
                step_min, step_max: 步长范围
                top_n: 候选最近网格数
                angle_thresh_deg: 与当前方向夹角阈值（度）

            返回:
                route: list of (y, x), 路径点列表
            """
            nav_matrix = self.get_navigation_matrix()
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

                # 可以在实际游走时更新 visited，不在这里修改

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

    def plan_global_route_v2(self, start_x, start_y,
                         radius_min=3, radius_max=9, max_steps=5000,
                         angle_thresh_deg=75):
        """
        基于原始 visit_matrix，用局部候选点与方向约束规划全局路径。
        思路：
            1. 每个落点附近 ±radius_min 范围设置为 False（视为已访问）
            2. 下一个点在 >radius_min 且 <=radius_max 范围内的边缘挑选
            3. 没有合适点则逐步拓宽范围
            4. 方向尽量平滑（使用 angle_thresh_deg 控制）

        参数:
            start_x, start_y: 起点坐标
            输入采用通用扫描矩阵
            radius_min, radius_max: 搜索步长范围（像素级）
            max_steps: 最大步数
            angle_thresh_deg: 方向变化角阈值
        返回:
            route: list[(y, x)] 路径点序列
        """

        nav_matrix = self.get_navigation_matrix()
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

        return np.array(samples, dtype=int).reshape(-1, 2)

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

    def plan_global_route_v4(self, start_x, start_y,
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
        if visrat<self.coverage_switch:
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
        nav_matrix = self.get_navigation_matrix()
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
            self.global_route = []
            return [] 
        if use_shortest_path:
            self.global_route=self.refine_shortest_route(all_samples,start_x, start_y)

        else:
            self.global_route=self.refine_spiral_routev1(all_samples,start_x, start_y)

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

