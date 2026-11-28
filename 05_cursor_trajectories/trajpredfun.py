"""Train trajectory models and combine their estimates with heading and timing rules."""
import math
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from readdatav1 import (validate_trajectory, compute_speeds, compute_accelerations,
                       compute_distances, compute_directions, compute_differences,
                       compute_differencesea)

Glendlen = 2  # Original endpoint stopping tolerance, in pixels.

def calculate_projection_percent(start_point, end_point, middle_point):
    # 计算起始点和终点之间的向量
    vector_start_to_end = (end_point[0] - start_point[0], end_point[1] - start_point[1])
    
    # 计算起始点到中间点的向量
    vector_start_to_middle = (middle_point[0] - start_point[0], middle_point[1] - start_point[1])
    
    # 计算长度
    length_start_to_end = (vector_start_to_end[0] ** 2 + vector_start_to_end[1] ** 2) ** 0.5
    length_start_to_middle = (vector_start_to_middle[0] ** 2 + vector_start_to_middle[1] ** 2) ** 0.5
    
    # 计算投影比例
    if length_start_to_end == 0:
        return 0.0  # 避免除以零的情况

    projection_length = (vector_start_to_middle[0] * vector_start_to_end[0] + 
                          vector_start_to_middle[1] * vector_start_to_end[1]) / length_start_to_end
    
    # 投影在起始点到终点之间的比例
    percentage_from_start = projection_length / length_start_to_end
    
    # 距离终点的百分比
    percentage_to_end = (1 - percentage_from_start) 
    
    return percentage_to_end


def extract_features(trajectory):
    positions = trajectory['positions']
    times = trajectory['times']
    validate_trajectory(trajectory)
    if np.linalg.norm(positions[-1] - positions[0]) == 0:
        raise ValueError('Training features require distinct start and end points.')
    speeds = compute_speeds(positions, times)
    accelerations = compute_accelerations(speeds, times)
    positions=positions-positions[0]
    start_point = positions[0]
    end_point = positions[-1]
    
    distances_from_start = compute_distances(positions, start_point)
    distances_from_end = compute_distances(positions, end_point)
    
    directions_from_start = compute_directions(positions, start_point)
    directions_from_end = compute_directions(positions, end_point)

    differences,dif_ang = compute_differences(positions,end_point)


    diffpo,dis1=compute_differencesea(positions)
    features = []
    num_positions = len(positions)
    sumdistant=np.linalg.norm(start_point-end_point)
    # print(dis1[0])
    for i in range(num_positions):
        feature = {
            'position': positions[i],
            'distance_from_start': distances_from_start[i],
            'distance_from_end': distances_from_end[i],
            'direction_from_start': directions_from_start[i],
            'direction_from_end': directions_from_end[i],
            'difference': differences[i],
            'relative_dis':  calculate_projection_percent(start_point, end_point, positions[i]),#distances_from_end[i]/sumdistant,
            'disfromend': distances_from_end[i]/sumdistant,
            'relative_ang':  dif_ang[i],#np.arctan2(differences[1], differences[0]),#dif_ang[i],
            'relative_len':  (np.linalg.norm(differences[i])),
            'dis1':  dis1[i],#dis1[i]/sumdistant,
            'None': 0
        }
        if i<num_positions-1:
            feature['speeds'] = speeds[i]
        else:
            feature['speeds'] = 0
        if i <num_positions-1:
            feature['timeinv'] = times[i+1] - times[i]
            feature['timeinv']=feature['timeinv']/(1/500)
        else:
            feature['timeinv'] = 0
        
        features.append(feature)
    

    glbalfeature=[{
            'all_distant':sumdistant,
            'all_len':num_positions,
    }]
    return features,glbalfeature


def round_or_set_sign(vx, vy):
    rounded_vx = round(vx)
    rounded_vy = round(vy)

    # 如果两个值都被四舍五入为0
    if (rounded_vx, rounded_vy) == (0, 0):
        # 选择远离0的值，如果两个值相等则任意选择一个
        if abs(vx) > abs(vy):
            return (rounded_vx, -1) if vx < 0 else (1, rounded_vy)
        else:
            return (-1, rounded_vx) if vy < 0 else (rounded_vy, 1)
    else:
        # 否则，正常输出四舍五入的结果
        return (rounded_vx, rounded_vy)


def predict_with_randomness(model, X):
    # 获取 mu 和 log_sigma
    y_pred =model(X, training=False)

    # y_pred = model.predict(X)
    # mu = y_pred[:, :len(y_pred[0])//2]
    # log_sigma = y_pred[:, len(y_pred[0])//2:]
    # sigma = np.exp(log_sigma)

    # # 从分布中采样
    # sampled_output = mu + sigma * np.random.normal(size=mu.shape)
    mu, log_sigma = y_pred[0]  # 直接提取 mu 和 log_sigma

    # 计算 sigma
    sigma = np.exp(log_sigma)

    # 从分布中采样一个标量值
    sampled_output = mu + sigma * np.random.normal()
    sampled_output_value = sampled_output.numpy()  # 获取标量值
    sampled_output_value=np.random.normal(sampled_output_value, abs(sampled_output_value)/3)
    # 设定 80% 范围
    lower_bound = mu - 0.8 * sigma
    lower_bound=lower_bound.numpy()
    # upper_bound = mu + 0.8 * sigma

    # 判断 sampled_output_value 是否在 80% 范围内
    if sampled_output_value < lower_bound:
        sampled_output_value = mu - random.uniform(0.5,0.83) * sigma
        sampled_output_value=sampled_output_value.numpy()
    # elif sampled_output_value > upper_bound:
    #     sampled_output_value = upper_bound
    
    return sampled_output_value


def predict_with_randomnessang(model, X):
    # 获取 mu 和 log_sigma
    y_pred =model(X, training=False)

    # y_pred = model.predict(X)
    # mu = y_pred[:, :len(y_pred[0])//2]
    # log_sigma = y_pred[:, len(y_pred[0])//2:]
    # sigma = np.exp(log_sigma)

    # # 从分布中采样
    # sampled_output = mu + sigma * np.random.normal(size=mu.shape)
    mu, log_sigma = y_pred[0]  # 直接提取 mu 和 log_sigma

    # 计算 sigma
    # sigma = np.exp(log_sigma)
    sigma=mu
    # 从分布中采样一个标量值
    # sampled_output = mu + sigma * np.random.normal()
    sampled_output = 0 + sigma * np.random.normal()
    sampled_output_value = sampled_output.numpy()  # 获取标量值
    # sampled_output_value=random.choice([-1,1])*sampled_output_value
    return sampled_output_value


def smooth_angle_transition(current_angle, previous_angle):


    ## ok version
    """Smooths the transition between angles."""
    angle_diff = current_angle - previous_angle
    if abs(angle_diff) > np.pi:
        if angle_diff < 0:
            angle_diff += 2 * np.pi
        else:
            angle_diff -= 2 * np.pi
        if abs(angle_diff)>np.pi/3:
            angle_diff=math.copysign(1, angle_diff)*np.pi/3
    smchange=10/180*np.pi
    if abs(angle_diff)<smchange:
        angle_diff=math.copysign(1, angle_diff)*np.random.normal(0, abs(smchange)/2)
        # a=1
    angad=(np.random.normal(angle_diff, abs(angle_diff)/3))

    smoothed_angle = previous_angle +angad
    smoothed_angle = (smoothed_angle + np.pi) % (2 * np.pi) - np.pi
    # smoothed_angle = previous_angle +angle_diff
    return smoothed_angle


def generate_trajectory(model,model3, start_point, end_point, n_steps=10):
    model2=model3[0]
    modelt=model3[1]
    orstart,orend=start_point, end_point
    start_point, end_point=start_point-start_point, end_point-start_point
    trajectory = [start_point]
    current_point = np.array(start_point)
    count=0
    speeds1=[]
    totalvec=end_point-start_point
    totalang=np.arctan2(totalvec[1], totalvec[0])
    totallen=np.linalg.norm(start_point - end_point)
    tempang,templen=[],[]
    counti=0
    glvec=end_point - start_point
    glvang=np.arctan2(glvec[1], glvec[0])
    glvangor=glvang
    glvang=glvang+random.uniform(-70,70)/180*np.pi
    # glvang=glvang
    # glvang=np.arctan2(-glvec[1], -glvec[0])
    # randlen=random.randint(3,6)
    randlen=1
    randfac=random.choice([-1,1])
    # for _ in range(n_steps):
    # while  any(current_point!=end_point):
    fac1=random.uniform(0.5,1)
    fac2=1-fac1
    previous_angle = glvang
    outime=[]
    current_time=0
    outime=[current_time]
    while np.linalg.norm(current_point - end_point)>Glendlen:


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
        # relative_dis1= distance_from_end/totallen
        relative_dis1=calculate_projection_percent(start_point, end_point, current_point)
        relative_dis2= distance_from_end/totallen

        ang1=np.arctan2(-direction_from_end[1], -direction_from_end[0])
        # ang1=0
        # tarang = np.array(model(np.array([relative_dis1]),training=False)[0])
        # np.array([[1.0, 1.0]])
        indata=np.array([[relative_dis1,relative_dis2]])
        tarang = predict_with_randomnessang(model,indata )
        # if abs(tarang)>0.25*np.pi:
        #     a=1
        
        # tarang=tarang[0]
        if counti<randlen:
        # if False:
            # tarang=tarang+random.uniform(-180,180)/180*np.pi
            tarang=glvang+random.uniform(-10,10)/180*np.pi
            fiange=tarang
        else:
            prevec=current_point
            tarang=0
            nowvec = np.array([np.cos(ang1 + tarang), np.sin(ang1 + tarang)])
            # smoothed_angle = smooth_angle_transition(np.arctan2(nowvec[1], nowvec[0]), np.arctan2(prevec[1], prevec[0]))
            smoothed_angle = smooth_angle_transition(np.arctan2(nowvec[1], nowvec[0]), previous_angle)

            fiange = smoothed_angle
            previous_angle = fiange

        target_length = predict_with_randomness(model2, indata)
        
        if target_length>2:
            target_length1=np.random.normal(target_length, target_length/2)
            if target_length1<target_length*0.7:
                target_length1=target_length*random.uniform(0.8,1.2)
            target_length=target_length1
        target_length=abs(target_length)
        templen.append(target_length)
        vx,vy=target_length*np.cos(fiange),target_length*np.sin(fiange)
        vx,vy=round_or_set_sign(round(vx),round(vy))
        next_point = current_point+np.array([(vx),(vy)])
        next_point=np.array([int(next_point[0]),int(next_point[1])])
  
        trajectory.append(next_point)
        
        
        
        if counti==0:
            outime1=3*abs(predict_with_randomness(modelt,indata ))
            # outime1=np.random.normal(outime1, abs(outime1)/3)
        else:
            outime1=0

        if outime1<0.96:
            # outime1=random.uniform(0.96,1.03) 
            outime1=1 + 0.15 * np.random.normal()
            
        current_time=current_time+outime1*(1/500)
        outime.append(current_time)
        current_point = next_point
        counti=1+counti
        if counti>1000:
            break
    # print(max(templen))
    
    return np.array(trajectory)+orstart,templen,outime


def getfeature(instr, all_features):
    temx=[]
    for feature in all_features:
        temx.append([
            feature[instr]
        ])
    return temx


def custom_loss(y_true, y_pred):
    # Determine the number of features from the shape of y_true
    num_features = tf.shape(y_true)[1]

    # Split y_pred into mu and log_sigma
    mu = y_pred[:, :num_features]
    log_sigma = y_pred[:, num_features:]
    sigma = tf.exp(log_sigma)

    # Sample output from the distribution
    sampled_output = mu + sigma * tf.random.normal(tf.shape(mu))

    # Compute the mean squared error between the sampled output and the true values
    loss = tf.reduce_mean((sampled_output - y_true) ** 2)
    return loss


def mytrain(X, Y, epochs=300, batch_size=32, verbose=1):
    X = np.array(X)
    y = np.array(Y)

    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 构建模型
    model = Sequential()
    model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))  # 输入层
    model.add(Dense(32, activation='relu'))  # 隐藏层

    # 输出层，输出 mu 和 log_sigma
    # model.add(Dense(len(y[0]) * 2))  # 输出维度为 2 * 输出长度 (mu 和 log_sigma)
    # model.add(Dense( 2))  # 输出维度为 2 * 输出长度 (mu 和 log_sigma)
    model.add(Dense(2 * y_train.shape[1]))  # 输出维度为 2 * 输出长度 (mu 和 log_sigma)

    # 编译模型
    model.compile(optimizer='adam', loss=custom_loss)

    # 训练模型
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=verbose)#,verbose=0

    return model


def myplotcompare(poshum, timehum, posai_list, timeai_list, show=False):
    # Convert inputs to numpy arrays
    timehumnp = np.array(timehum)

    # Extract position data for human
    positionshum = np.array(poshum)
    samxhum = positionshum[:, 0]
    samyhum = positionshum[:, 1]

    # Calculate speeds and distances for human
    timehumdif = np.diff(timehumnp)
    speedhum = np.sqrt(np.diff(samxhum)**2 + np.diff(samyhum)**2) / timehumdif
    distance_hum = np.linalg.norm(positionshum[1:] - positionshum[:-1], axis=1)

    # Create a figure with subplots (vertically oriented)
    # fig, axs = plt.subplots(4, 1, figsize=(10, 16))  # 4 rows, 1 column
    fig, axs = plt.subplots(5, 1, figsize=(16, 10))  # 4 rows, 1 column
    # Subplot 1: Compare position of hum and ai
    axs[0].plot(samxhum, samyhum, label='Position Hum', color='blue')
    axs[0].scatter(samxhum[0], samyhum[0], color='red', marker='*', s=100, label='Start Point Hum')  # 起始点

    for i, (posai, timeai) in enumerate(zip(posai_list, timeai_list)):
        positionsai = np.array(posai)
        samxai = positionsai[:, 0]
        samyai = positionsai[:, 1]
        
        axs[0].plot(samxai, samyai, label=f'Position AI {i+1}', color=np.random.rand(3,))

    axs[0].set_title('Position Comparison')
    axs[0].set_xlabel('X Position')
    axs[0].set_ylabel('Y Position')
    axs[0].legend()
    axs[0].grid()

    # Subplot 2: Speeds over time
    axs[1].plot(timehumnp[1:], speedhum, label='Speed Hum', color='blue')
    for i, (posai, timeai) in enumerate(zip(posai_list, timeai_list)):
        timeainp = np.array(timeai)
        timeaidif = np.diff(timeainp)
        positionsai = np.array(posai)
        samxai = positionsai[:, 0]
        samyai = positionsai[:, 1]

        speedai = np.sqrt(np.diff(samxai)**2 + np.diff(samyai)**2) / timeaidif
        axs[1].plot(timeainp[1:], speedai, label=f'Speed AI {i+1}', color=np.random.rand(3,))

    axs[1].set_title('Speed Over Time')
    axs[1].set_xlabel('Elapsed time (s)')
    axs[1].set_ylabel('Speed (px/s)')
    axs[1].legend()
    axs[1].grid()

    # Subplot 3: Distances between consecutive points
    distance_hum = np.linalg.norm(positionshum[1:] - positionshum[:-1], axis=1)
    axs[2].plot(timehumnp[1:], distance_hum, label='Distance Hum', color='blue')
    for i, (posai, timeai) in enumerate(zip(posai_list, timeai_list)):
        timeainp = np.array(timeai)
        positionsai = np.array(posai)
        distance_ai = np.linalg.norm(positionsai[1:] - positionsai[:-1], axis=1)
        axs[2].plot(timeainp[1:], distance_ai, label=f'Distance AI {i+1}', color=np.random.rand(3,))

    axs[2].set_title('Distance Between Consecutive Points')
    axs[2].set_xlabel('Elapsed time (s)')
    axs[2].set_ylabel('Step length (px)')
    axs[2].legend()
    axs[2].grid()

    # Subplot 4: Time intervals
    axs[3].plot(range(1, len(timehumdif) + 1), timehumdif, label='Time Interval Hum', color='blue')
    for i, (posai, timeai) in enumerate(zip(posai_list, timeai_list)):
        timeainp = np.array(timeai)
        timeaidif = np.diff(timeainp)
        axs[3].plot(range(1, len(timeaidif) + 1), timeaidif, label=f'Time Interval AI {i+1}', color=np.random.rand(3,))

    axs[3].set_title('Time Intervals')
    axs[3].set_xlabel('Index')
    axs[3].set_ylabel('Time interval (s)')
    axs[3].legend()
    axs[3].grid()
    # Subplot 5: Angles between consecutive points
    # 计算人类的位置角度
    angle_hum = np.arctan2(positionshum[1:, 1] - positionshum[:-1, 1], 
                            positionshum[1:, 0] - positionshum[:-1, 0])
    axs[4].plot(timehumnp[1:], angle_hum, label='Angle Hum', color='blue')

    for i, (posai, timeai) in enumerate(zip(posai_list, timeai_list)):
        timeainp = np.array(timeai)
        positionsai = np.array(posai)
        angle_ai = np.arctan2(positionsai[1:, 1] - positionsai[:-1, 1], 
                            positionsai[1:, 0] - positionsai[:-1, 0])
        axs[4].plot(timeainp[1:], angle_ai, label=f'Angle AI {i+1}', color=np.random.rand(3,))

    axs[4].set_title('Step Heading (absolute atan2 orientation)')
    axs[4].set_xlabel('Elapsed time (s)')
    axs[4].set_ylabel('Angle (radians)')
    axs[4].legend()
    axs[4].grid()



    plt.tight_layout()
    if show:
        plt.show()
    return fig
