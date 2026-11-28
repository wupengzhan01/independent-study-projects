"""Minimum-spanning-tree ordering trial. The circuit step fails on an ordinary tree."""
import math
import networkx as nx

def calculate_distance(point1, point2):
    return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def solve_tsp(points, L2_threshold):
    # 创建完全图
    G = nx.Graph()

    # 添加节点
    for i, point in enumerate(points):
        G.add_node(i, pos=point)

    # 添加边，满足距离条件的边
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if calculate_distance(points[i], points[j]) <= L2_threshold:
                G.add_edge(i, j, weight=calculate_distance(points[i], points[j]))

    # 使用最小生成树算法（MST）
    mst = nx.minimum_spanning_tree(G)

    # 从 MST 中获取欧拉路径
    eulerian_path = list(nx.eulerian_circuit(mst))

    # 将欧拉路径转换为 TSP 路径
    tsp_path = [node for node, _ in eulerian_path]

    # 添加回到起点的边，形成闭合路径
    tsp_path.append(tsp_path[0])

    # 重建坐标路径
    optimal_path_coordinates = [points[i] for i in tsp_path]

    return optimal_path_coordinates
