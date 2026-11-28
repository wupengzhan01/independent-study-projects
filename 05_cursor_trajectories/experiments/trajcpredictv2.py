"""Predict step length, relative angle and speed from relative distance."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from .trajread import *
import time
import random
if _RUN_ARCHIVED_DEMO:
    filename = 'mousetraj.txt'  # 替换为实际的文件路径
    trajectories = read_trajectories(filename)


def compute_speeds(positions, times):
    # Compute differences in positions and times
    position_diffs = np.diff(positions, axis=0)
    time_diffs = np.diff(times)
    if len(np.array(np.where(time_diffs==0)))>1:
        time_diffs[np.array(np.where(time_diffs==0))]=time_diffs[np.array(np.where(time_diffs==0))-1]

    # Compute speeds, with potential division by zero handling
    speeds = np.linalg.norm(position_diffs, axis=1) / time_diffs
    
    # Handle division by zero by using the previous speed where time_diffs is zero
    speeds_with_handling = np.copy(speeds)
    zero_time_diff_indices = np.where(time_diffs == 0)[0]
    
    for index in zero_time_diff_indices:
        if index > 0:
            speeds_with_handling[index] = speeds_with_handling[index - 1]
        else:
            speeds_with_handling[index] = 0  # Or some other default value if there's no previous speed

    return speeds_with_handling
def compute_accelerations(speeds, times):
    accelerations = np.diff(speeds) / np.diff(times[:-1])
    return accelerations

def compute_distances(points, reference_point):
    return np.linalg.norm(points - reference_point, axis=1)

def compute_directions(points, reference_point):
    directions = points - reference_point
    norms = np.linalg.norm(directions, axis=1).reshape(-1, 1)
    res = np.where(norms > 0, directions / norms, 0)
    return res
def compute_differences(positions,endpoint):
    differences = []
    angle=[]
    for i in range(len(positions) - 1):
        diff = np.array(positions[i + 1]) - np.array(positions[i])
        endpointdir=endpoint-np.array(positions[i])
        endpointdirang=np.arctan2(endpointdir[1], endpointdir[0])
        diffang=np.arctan2(diff[1], diff[0])
        angle.append(diffang-endpointdirang) 
        differences.append(diff.tolist())
    # Add a zero vector for the last position as it has no next point
    differences.append([0, 0])


    angle.append(0) 
    return differences,angle

def extract_features(trajectory):
    positions = trajectory['positions']
    times = trajectory['times']
    speeds = compute_speeds(positions, times)
    accelerations = compute_accelerations(speeds, times)

    start_point = positions[0]
    end_point = positions[-1]
    
    distances_from_start = compute_distances(positions, start_point)
    distances_from_end = compute_distances(positions, end_point)
    
    directions_from_start = compute_directions(positions, start_point)
    directions_from_end = compute_directions(positions, end_point)

    differences,dif_ang = compute_differences(positions,end_point)

    features = []
    num_positions = len(positions)
    sumdistant=np.linalg.norm(start_point-end_point)
    for i in range(num_positions):
        feature = {
            'position': positions[i],
            'distance_from_start': distances_from_start[i],
            'distance_from_end': distances_from_end[i],
            'direction_from_start': directions_from_start[i],
            'direction_from_end': directions_from_end[i],
            'difference': differences[i],
            'relative_dis':  distances_from_start[i]/sumdistant,
            'relative_ang':  dif_ang[i],
            'relative_len':  (np.linalg.norm(differences[i])),
            'None': 0
        }
        if i<num_positions-1:
            feature['speeds'] = speeds[i]
        else:
            feature['speeds'] = 0
        if i > 0:
            feature['timeinv'] = times[i] - times[i-1]
        else:
            feature['timeinv'] = 0
        
        features.append(feature)
    
    return features
# 提取特征
if _RUN_ARCHIVED_DEMO:
    all_features = []
    for trajectory in trajectories:
        features = extract_features(trajectory)
        all_features.extend(features)

    # 准备数据
    X = []
    y = []
    timeinv_values = [feature['timeinv'] for feature in all_features]
    speeds_values = [feature['speeds'] for feature in all_features]
    relative_len1 = [feature['relative_len'] for feature in all_features]
    # Find maximum values
    max_timeinv = max(timeinv_values)
    max_speeds = max(speeds_values)
    relative_len1max=max(relative_len1)
    for feature in all_features:
        X.append([
            feature['relative_dis']
            # feature['distance_from_start'],
            # feature['distance_from_end'],

            # feature['direction_from_end'][0],
            # feature['direction_from_end'][1]
        ])
        # y.append([feature['speed'], feature['acceleration']])
        # y.append([feature['timeinv']])
        # y.append([feature['difference'][0],feature['difference'][1],feature['timeinv'],feature['speeds']/max_speeds])
        # y.append([feature['difference'][0],feature['difference'][1],np.linalg.norm(feature['difference'])])
        y.append([feature['relative_len']/relative_len1max,feature['relative_ang'],feature['speeds']/max_speeds])

    

    X = np.array(X)
    y = np.array(y)

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 构建模型
    model = Sequential()
    model.add(Dense(160, input_dim=X.shape[1], activation='relu'))
    model.add(Dense(len(y[0])))  # 输出为位置 (x, y)

    # 编译模型
    model.compile(optimizer='adam', loss='mse')

    # 训练模型
    history = model.fit(X_train, y_train, epochs=700, batch_size=32, validation_split=0.2,verbose=0)

# 可视化训练过程
# 可视化训练过程
import matplotlib.pyplot as plt
# plt.plot(history.history['loss'], label='train')
# plt.plot(history.history['val_loss'], label='validation')
# plt.legend()
# plt.show()
# a=1


def generate_trajectory(model, start_point, end_point, n_steps=10):
    trajectory = [start_point]
    current_point = start_point
    count=0
    speeds1=[]
    totalvec=end_point-start_point
    totalang=np.arctan2(totalvec[1], totalvec[0])
    totallen=np.linalg.norm(start_point - end_point)
    tempang,templen=[],[]
    for _ in range(n_steps):
        distance_from_start = np.linalg.norm(current_point - start_point)
        distance_from_end = np.linalg.norm(current_point - end_point)
        if distance_from_start>0:
            direction_from_start = (current_point - start_point) / distance_from_start 
        else:
            direction_from_start=np.array([0,0])
        if distance_from_end>0:
            direction_from_end = (current_point - end_point) / distance_from_end  
        else:
            direction_from_end=np.array([0,0])
        relative_dis1= distance_from_end/totallen
        ang1=np.arctan2(-direction_from_end[1], -direction_from_end[0])
        # features = np.array([[
        #     distance_from_start,
        #     distance_from_end,
        #     # direction_from_start[0],
        #     # direction_from_start[1],
        #     direction_from_end[0],
        #     direction_from_end[1]
        # ]])
        # vx, vy, target_length = np.array(model(features,training=False)[0])
        # vx, vy, target_length = model.predict(features,verbose=0)[0]
        target_length,tarang,speed = np.array(model(np.array([relative_dis1]),training=False)[0])
        tarang=tarang+random.uniform(-10,10)/180*np.pi
        # tempang.append(tarang)
        speeds1.append(speed)
        target_length=relative_len1max*target_length
        if target_length>1:
            target_length=random.choice([int(target_length),int(target_length)+1])
        templen.append(target_length)
        vx,vy=target_length*np.cos(ang1+tarang),target_length*np.sin(ang1+tarang)
        # next_point = current_point+np.array([int(vx),int(vy)])
        next_point = current_point+np.array([(vx),(vy)])
        next_point=np.array([int(next_point[0]),int(next_point[1])])
        # current_magnitude = np.sqrt(vx**2 + vy**2)

        # # Determine the scaling factor
        # scaling_factor = target_length / current_magnitude

        # # Scale vx and vy
        # vx_scaled = vx * scaling_factor
        # vy_scaled = vy * scaling_factor
        # next_point = current_point+np.array([vx_scaled,vy_scaled])
        # pred1[2]*max_timeinv*pred1[3]*max_speeds
        # next_point = current_point+model.predict(features)[0]

        trajectory.append(next_point)
        

        current_point = next_point

    print(max(templen))
    return np.array(trajectory),templen,speeds1

# 示例起始点和终点

if _RUN_ARCHIVED_DEMO:
    indx=8
    positions = trajectories[indx]['positions']
    times1 = trajectories[indx]['times']
    samx = positions[:, 0]
    samy = positions[:, 1]
    # start_point = np.array([0, 0])
    # end_point = np.array([10, 10])

    start_point =  positions[0]
    end_point = positions[-1]
    st=time.time()
    generated_trajectory,len1,speeds1 = generate_trajectory(model, start_point, end_point,len(positions))
    print(time.time()-st)
    # 可视化生成的轨迹
    plt.figure()
    plt.plot(generated_trajectory[:, 0], generated_trajectory[:, 1],marker='.')


    plt.plot(samx, samy, marker='.')

    plt.title('Generated Trajectory')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend(['AI','humen'])
    plt.show()


    plt.figure()
    plt.plot(np.array(len1))
    plt.plot(np.linalg.norm(np.diff(generated_trajectory, axis=0),axis=1))
    plt.plot(np.linalg.norm(np.diff(positions, axis=0),axis=1))
    plt.show()

    plt.figure()
    plt.plot(np.array(speeds1)*max_speeds)
    speeds2 = compute_speeds(positions, times1)
    plt.plot(speeds2)
    plt.show()
    a=1
