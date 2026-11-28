"""Generate a trajectory between two endpoints."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
import time
import random
from .readdatav1 import *
from tensorflow.keras.models import load_model
import os
import math
if _RUN_ARCHIVED_DEMO:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 只显示错误信息

# 可视化训练过程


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


def generate_trajectory( start_point, end_point):
    model2=modely2
    modelt=modeltime

    model=modely1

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
    glvang=glvang+random.uniform(-70,70)/180*np.pi

    randlen=1

    fac1=random.uniform(0.5,1)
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
        relative_dis1=calculate_projection_percent(start_point, end_point, current_point)
        relative_dis2= distance_from_end/totallen

        ang1=np.arctan2(-direction_from_end[1], -direction_from_end[0])

        indata=np.array([[relative_dis1,relative_dis2]])
        tarang = predict_with_randomnessang(model,indata )

        if counti<randlen:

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
        # templen.append(target_length)
        vx,vy=target_length*np.cos(fiange),target_length*np.sin(fiange)
        vx,vy=round_or_set_sign(round(vx),round(vy))
        next_point = current_point+np.array([(vx),(vy)])
        next_point=np.array([int(next_point[0]),int(next_point[1])])
  
        trajectory.append(next_point)
        
        
        
        if counti==0:
            outime1=3*abs(predict_with_randomness(modelt,indata ))
        else:
            outime1=0

        if outime1<0.96:
            outime1=1 + 0.15 * np.random.normal()
            
        current_time=outime1*(1/500)
        outime.append(current_time)
        current_point = next_point
        counti=1+counti
        if counti>1000:
            break
    
    return np.array(trajectory)+orstart,outime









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




if _RUN_ARCHIVED_DEMO:
    Glendlen=4
    modely1 = tf.keras.models.load_model('modely1.keras',custom_objects={'custom_loss': custom_loss})
    modely2 = tf.keras.models.load_model('modely2.keras',custom_objects={'custom_loss': custom_loss})
    modeltime = tf.keras.models.load_model('modeltime.keras',custom_objects={'custom_loss': custom_loss})


