"""Compare one recorded drag with one generated drag."""
import numpy as np
import matplotlib.pyplot as plt

def myplotcompare(poshum, timehum, posai, timeai):
    # Convert inputs to numpy arrays
    timehumnp = np.array(timehum)
    timeainp = np.array(timeai)

    # Compute differences for speed and time intervals
    timehumdif = np.diff(timehumnp)
    timeaidif = np.diff(timeainp)

    # Extract position data
    positionshum = np.array(poshum)
    positionai = np.array(posai)
    samxhum = positionshum[:, 0]
    samyhum = positionshum[:, 1]
    samxai = positionai[:, 0]
    samyai = positionai[:, 1]

    # Calculate speeds
    speedhum = np.sqrt(np.diff(samxhum)**2 + np.diff(samyhum)**2) / timehumdif
    speedai = np.sqrt(np.diff(samxai)**2 + np.diff(samyai)**2) / timeaidif

    # Calculate distances between consecutive points
    distance_hum = np.linalg.norm(positionshum[1:] - positionshum[:-1], axis=1)
    distance_ai = np.linalg.norm(positionai[1:] - positionai[:-1], axis=1)

    # Create a figure with subplots (vertically oriented)
    fig, axs = plt.subplots(4, 1, figsize=(10, 16))  # 4 rows, 1 column
    
    # Subplot 1: Compare position of hum and ai
    axs[0].plot(samxhum, samyhum, label='Position Hum', color='blue')
    axs[0].plot(samxai, samyai, label='Position AI', color='orange')
    axs[0].set_title('Position Comparison')
    axs[0].set_xlabel('X Position')
    axs[0].set_ylabel('Y Position')
    axs[0].legend()
    axs[0].grid()

    # Subplot 2: Speeds over time
    axs[1].plot(timehumnp[1:], speedhum, label='Speed Hum', color='blue')
    axs[1].plot(timeainp[1:], speedai, label='Speed AI', color='orange')
    axs[1].set_title('Speed Over Time')
    axs[1].set_xlabel('Time')
    axs[1].set_ylabel('Speed')
    axs[1].legend()
    axs[1].grid()

    # Subplot 3: Distances between consecutive points
    axs[2].plot(timehumnp[1:], distance_hum, label='Distance Hum', color='blue')
    axs[2].plot(timeainp[1:], distance_ai, label='Distance AI', color='orange')
    axs[2].set_title('Distance Between Consecutive Points')
    axs[2].set_xlabel('Time')
    axs[2].set_ylabel('Distance')
    axs[2].legend()
    axs[2].grid()

    # Subplot 4: Time intervals
    axs[3].plot(timehumnp[1:], timehumdif, label='Time Interval Hum', color='blue')
    axs[3].plot(timeainp[1:], timeaidif, label='Time Interval AI', color='orange')
    axs[3].set_title('Time Intervals')
    axs[3].set_xlabel('Time')
    axs[3].set_ylabel('Time Interval')
    axs[3].legend()
    axs[3].grid()

    plt.tight_layout()
    plt.show()
