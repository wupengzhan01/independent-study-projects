"""Train angle, step-length and time-interval models."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
# from .trajread import *
import time
import random
from .readdatav1 import *
from tensorflow.keras.models import load_model
import os
import math
if _RUN_ARCHIVED_DEMO:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 只显示错误信息

# 可视化训练过程
# 可视化训练过程
import matplotlib.pyplot as plt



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

# 在推理过程中，你可以像这样使用模型：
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

    return sampled_output_value


# 在推理过程中，你可以像这样使用模型：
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


def calculate_angle_between_vectors(vector_a, vector_b):
    # 计算两个向量的点积
    dot_product = np.dot(vector_a, vector_b)
    # 计算两个向量的模长
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)
    # 计算夹角的余弦值
    cos_angle = dot_product / (norm_a * norm_b)
    # 将余弦值限制在 [-1, 1] 范围内，以避免数值精度问题
    cos_angle = np.clip(cos_angle, -1, 1)
    # 使用 np.arccos 计算夹角的弧度值
    angle_rad = np.arccos(cos_angle)
    
    # 使用叉积来确定角度的方向
    # 叉积的z分量（由于是二维向量，我们只取z分量）将告诉我们角度的方向
    cross_product = np.cross(vector_a, vector_b)
    diff=vector_a-vector_b
    diffang=np.arctan2(diff[1], diff[0])
    if  diffang<0:
        angle_rad
    # 如果叉积的z分量为正，则角度是逆时针（正），否则是顺时针（负）
    if cross_product[2] > 0:
        # 角度已经是正确的，不需要调整
        pass
    else:
        # 角度需要调整为顺时针，即加上2π
        angle_rad = 2 * np.pi - angle_rad

    return angle_rad

def smooth_angle_transition(current_angle, previous_angle):


    ## ok version
    """Smooths the transition between angles."""
    angle_diff = current_angle - previous_angle
    if abs(angle_diff) > np.pi:
        if angle_diff < 0:
            angle_diff += 2 * np.pi
        else:
            angle_diff -= 2 * np.pi
    # smoothed_angle = previous_angle + angle_diff
        if abs(angle_diff)>np.pi/3:
            angle_diff=math.copysign(1, angle_diff)*np.pi/3
    smchange=10/180*np.pi
    if abs(angle_diff)<smchange:
        angle_diff=math.copysign(1, angle_diff)*np.random.normal(0, abs(smchange)/2)
        # a=1
    angad=(np.random.normal(angle_diff, abs(angle_diff)/3))
    # if abs(angle_diff)>np.pi/3:
    #     a=1
    # smoothed_angle = previous_angle -math.copysign(1, angle_diff)*abs(np.random.normal(0, abs(angle_diff)))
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

            # ang11.append(smoothed_angle-np.arctan2(prevec[1], prevec[0]))
            fiange = smoothed_angle
            previous_angle = fiange
            # ## ver1
            # nowvec=np.array([np.cos(ang1+randfac*tarang),np.sin(ang1+randfac*tarang)])
            # prevec=current_point
            # preang=np.arctan2(prevec[1], prevec[0])
            # nowang=np.arctan2(nowvec[1], nowvec[0])
            # difang=nowang-preang
            # if abs(difang)>np.pi:
            #     if difang<0:
            #         difang=2*np.pi+difang
            #     else:
            #         difang=-2*np.pi+difang
             #     if abs(difang)>np.pi/2:
            #         difang=math.copysign(1, difang)*np.pi/2
            # fiange=preang+math.copysign(1, difang)*np.random.normal(abs(difang), abs(difang)/2)
            # ## debug
            # prevec=current_point-trajectory[counti-1]
            # nowvec=np.array([np.cos(ang1+randfac*tarang),np.sin(ang1+randfac*tarang)])
            ## 取中间值
            # vecdir=fac1*nowvec+fac2*prevec
            # fiange=np.arctan2(vecdir[1], vecdir[0])
            # prevec=current_point
            # preang=np.arctan2(prevec[1], prevec[0])
            # preang=np.arctan2(glvec[1], glvec[0])
            
            # nowang=np.arctan2(nowvec[1], nowvec[0])
            # difang=nowang-preang
            # if abs(difang)>np.pi:
            #     if difang<0:
            #         difang=2*np.pi+difang
            #     else:
            #         difang=-2*np.pi+difang
            #     if abs(difang)>np.pi/2:
            #         difang=math.copysign(1, difang)*np.pi/2
            # difang1=calculate_angle_between_vectors(nowvec,current_point)
                    
            # fiange=preang+math.copysign(1, difang)*random.uniform(0,abs(difang))
            ## ok
            # fiange=preang+math.copysign(1, difang)*np.random.normal(abs(difang), abs(difang)/2)
            # fiange=preang+math.copysign(1, difang)*np.random.normal(abs(difang), abs(difang)/2)
            # preang=np.arctan2(prevec[1], prevec[0])
            # fiange=(ang1+randfac*tarang)*0.5+preang*0.5
            
            # fiange=ang1+randfac*tarang 
            # fiange=ang1+random.uniform(-abs(tarang),abs(tarang))/180*np.pi

            # tarang=tarang+random.uniform(-10,10)/180*np.pi
            # fiange=ang1+tarang
        # print(ang1*180/np.pi)
        # print(tarang*180/np.pi)
        # print(fiange*180/np.pi)
        # fiange=ang1+tarang   #random.uniform(-abs(tarang),abs(tarang))
        # tardis = np.array(model2(np.array([relative_dis1]),training=False)[0])
        # target_length = predict_with_randomness(model2, np.array([relative_dis1]))
        target_length = predict_with_randomness(model2, indata)
        # if counti==0:
        #     fac1=totallen*tardis[0]/1

        # target_length=totallen*tardis[0]/fac1
        # target_length=tardis[0]
        if target_length>2:
            target_length=np.random.normal(target_length, target_length/2)
            # target_length=random.choice([int(target_length),int(target_length)+1])
        target_length=abs(target_length)
        templen.append(target_length)
        vx,vy=target_length*np.cos(fiange),target_length*np.sin(fiange)
        vx,vy=round_or_set_sign(round(vx),round(vy))
        next_point = current_point+np.array([(vx),(vy)])
        next_point=np.array([int(next_point[0]),int(next_point[1])])
  
        trajectory.append(next_point)
        
        outime1=predict_with_randomnessang(modelt,indata )
        outime.append(abs(outime1)*(1/500))
        current_point = next_point
        counti=1+counti
        if counti>1000:
            break
    # print(max(templen))
    
    return np.array(trajectory)+orstart,templen,outime




# def generate_trajectory(model,model2, start_point, end_point, n_steps=10):
#     orstart,orend=start_point, end_point
#     start_point, end_point=start_point-start_point, end_point-start_point
#     trajectory = [start_point]
#     current_point = np.array(start_point)
#     count=0
#     speeds1=[]
#     totalvec=end_point-start_point
#     totalang=np.arctan2(totalvec[1], totalvec[0])
#     totallen=np.linalg.norm(start_point - end_point)
#     tempang,templen=[],[]
#     counti=0
#     glvec=end_point - start_point
#     glvang=np.arctan2(glvec[1], glvec[0])
#     glvang=glvang+random.uniform(-60,60)/180*np.pi
#     # glvang=np.arctan2(-glvec[1], -glvec[0])
#     randlen=random.randint(3,6)
#     # for _ in range(n_steps):
#     while  any(current_point!=end_point):


#         distance_from_start = np.linalg.norm(current_point - start_point)
#         distance_from_end = np.linalg.norm(current_point - end_point)
#         if distance_from_start>0:
#             direction_from_start = (current_point - start_point) / distance_from_start 
#         else:
#             direction_from_start=np.array([0,0])
#         if distance_from_end>0:
#             direction_from_end = (current_point - end_point) / distance_from_end  
#         else:
#             direction_from_end=np.array([0,0])
#         relative_dis1= distance_from_end/totallen




#         # if distance_from_end>0:
#         #     direction_from_end = (current_point - end_point) / distance_from_end  
#         # else:
#         #     direction_from_end=np.array([0,0])
#         # relative_dis1= distance_from_end/totallen
#         ang1=np.arctan2(-direction_from_end[1], -direction_from_end[0])
#         # ang1=0
#         tarang = np.array(model(np.array([relative_dis1]),training=False)[0])
#         tarang=tarang[0]
#         if counti<randlen:
#         # if False:
#             # tarang=tarang+random.uniform(-180,180)/180*np.pi
#             tarang=glvang+random.uniform(-10,10)/180*np.pi
#             fiange=tarang
#         else:
#             fiange=ang1+random.uniform(-abs(tarang),abs(tarang))/180*np.pi

#             # tarang=tarang+random.uniform(-10,10)/180*np.pi
#             # fiange=ang1+tarang
#         # fiange=ang1+random.uniform(-abs(tarang),abs(tarang))/180*np.pi
#         tardis = np.array(model2(np.array([relative_dis1]),training=False)[0])
#         # if counti==0:
#         #     fac1=totallen*tardis[0]/1

#         # target_length=totallen*tardis[0]/fac1
#         target_length=tardis[0]
#         if target_length>2:
#             target_length=np.random.normal(target_length, target_length/2)
#             # target_length=random.choice([int(target_length),int(target_length)+1])
#         templen.append(target_length)
#         vx,vy=target_length*np.cos(fiange),target_length*np.sin(fiange)
#         vx,vy=round_or_set_sign(round(vx),round(vy))
#         next_point = current_point+np.array([(vx),(vy)])
#         next_point=np.array([int(next_point[0]),int(next_point[1])])
  
#         trajectory.append(next_point)
        

#         current_point = next_point
#         counti=1+counti
#     # print(max(templen))
    
#     return np.array(trajectory)+orstart,templen,speeds1



def getfeature(instr):
    temx=[]
    for feature in all_features:
        temx.append([
            feature[instr]
        ])
    return temx


## old
# def mytrain(X,Y):
        

#     X = np.array(X)
#     y = np.array(Y)

#     # 划分数据集
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#     # 构建模型
#     model = Sequential()
#     model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))  # 输入层
#     # model.add(Dense(80, input_dim=X.shape[1], activation='relu'))
#     model.add(Dense(32, input_dim=X.shape[1], activation='relu'))
#     model.add(Dense(len(y[0])))  # 输出为位置 (x, y)

#     # 编译模型
#     model.compile(optimizer='adam', loss='mse')

#     # 训练模型
#     history = model.fit(X_train, y_train, epochs=200, batch_size=32, validation_split=0.2)#,verbose=0

#     return model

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


def mytrain(X, Y):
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

    # 自定义损失函数
    # def custom_loss(y_true, y_pred):
    #     # 拆分为 mu 和 log_sigma
    #     mu = y_pred[:, :len(y[0])]
    #     log_sigma = y_pred[:, len(y[0]):]
    #     sigma = tf.exp(log_sigma)

    #     # 从分布中采样
    #     sampled_output = mu + sigma * tf.random.normal(tf.shape(mu))

    #     # 计算采样输出与真实值之间的 MSE
    #     loss = tf.reduce_mean((sampled_output - y_true) ** 2)
    #     return loss
    # 编译模型
    model.compile(optimizer='adam', loss=custom_loss)

    # 训练模型
    history = model.fit(X_train, y_train, epochs=300, batch_size=32, validation_split=0.2)#,verbose=0

    return model



if _RUN_ARCHIVED_DEMO:
    filename = 'mousedrag.txt'  # 替换为实际的文件路径
    trajectories = read_trajectories(filename)

    # for trajectory in trajectories:
    #     print(len(trajectory['positions']))

    # 提取特征
    all_features = []
    gallenfeature=[]
    for trajectory in trajectories:
        features,gallenfeature1 = extract_features(trajectory)
        all_features.extend(features)
        gallenfeature.extend(gallenfeature1)

    # 准备数据
    # X = []
    # y = []
    timeinv_values = [feature['timeinv'] for feature in all_features]
    speeds_values = [feature['speeds'] for feature in all_features]
    relative_len1 = [feature['relative_len'] for feature in all_features]
    # Find maximum values
    max_timeinv = max(timeinv_values)
    max_speeds = max(speeds_values)
    relative_len1max=max(relative_len1)

    resdisx=getfeature('relative_dis')

    resdisx2=getfeature('disfromend')

    resdisx = list(zip(resdisx, resdisx2))

    angy1=getfeature('relative_ang')
    angy2=getfeature('dis1')
    times12=getfeature('timeinv')

    indices_of_ones = [index for index, element in enumerate(resdisx) if element[0] == 1]
    temp1=[]
    temp2=[]
    for temp in indices_of_ones:
        temp1.append(resdisx[temp][0])
        temp2.append(angy2[temp][0])


    # modely1=mytrain(resdisx,angy1)
    # modely2=mytrain(resdisx,angy2)
    # modely1.save('modely1.keras')  # 保存为HDF5文件
    # modely2.save('modely2.keras')

    # modeltime=mytrain(resdisx,times12)
    # modeltime.save('modeltime.keras')  # 保存为HDF5文件

    # modely1 = tf.keras.models.load_model('modely1.keras')
    # modely2 = tf.keras.models.load_model('modely2.keras')

    modely1 = tf.keras.models.load_model('modely1.keras',custom_objects={'custom_loss': custom_loss})
    modely2 = tf.keras.models.load_model('modely2.keras',custom_objects={'custom_loss': custom_loss})
    modeltime = tf.keras.models.load_model('modeltime.keras',custom_objects={'custom_loss': custom_loss})

    indx=2
    positions = trajectories[indx]['positions']
    times1 = trajectories[indx]['times']
    samx = positions[:, 0]
    samy = positions[:, 1]
    # start_point = np.array([0, 0])
    # end_point = np.array([10, 10])

    start_point =  positions[0]
    end_point = positions[-1]


    # y1=modely2(np.array([1]), training=False)
    # print(y1.numpy())
    st=time.time()
    Glendlen=4
    # Glendlen=modely2(np.array([[1.0, 1.0]]), training=False).numpy().tolist()[0][0]
    # Glendlen=modely2(np.array([0]), training=False).numpy().tolist()[0][0]
    ang11=[]
    generated_trajectory,len1,speeds1 = generate_trajectory(modely1,[modely2,modeltime], start_point, end_point,len(positions))
    print(time.time()-st)
    # 可视化生成的轨迹
    plt.figure()
    plt.plot(generated_trajectory[:, 0], generated_trajectory[:, 1],marker='.')


    plt.plot(samx, samy, marker='.')
    start_x, start_y = generated_trajectory[0, :]  # 获取开始点的坐标
    plt.scatter(start_x, start_y, color='red', marker='o', s=100)  # 使用红色圆圈标记开始点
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

    for _ in range(10):
        # st=time.time()
        generated_trajectory,len1,speeds1 = generate_trajectory(modely1,[modely2,modeltime], start_point, end_point,len(positions))
        # print(time.time()-st)
        print(len(generated_trajectory[:, 0]))
        plt.plot(generated_trajectory[:, 0], generated_trajectory[:, 1],marker='.')

# plt.figure()
# diffpo,dis1=compute_differencesea(generated_trajectory)
# samx = positions[:, 0]
# samy = positions[:, 1]
        
# plt.subplot(3, 1, 1)  # 2行2列的子图布局，当前是第1个子图
# plt.plot(dis1)
# plt.subplot(3, 1, 2)  # 2行2列的子图布局，当前是第1个子图
# plt.plot(np.diff(np.array(samx)))

# plt.subplot(3, 1, 3)  # 2行2列的子图布局，当前是第1个子图
# plt.plot(np.diff(np.array(samy)))
# # plt.plot(samy)
# plt.show()
