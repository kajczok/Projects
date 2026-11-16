import time

import adafruit_vl53l0x
import board
from mpu6050 import mpu6050


i2c = board.I2C()
distance_sensor = adafruit_vl53l0x.VL53L0X(i2c)
motion_sensor = mpu6050(0x68)
movement_limit = 5.0

while True:
    gyro = motion_sensor.get_gyro_data()
    movement_magnitude = (
        gyro["x"] ** 2 + gyro["y"] ** 2 + gyro["z"] ** 2
    ) ** 0.5
    distance = distance_sensor.range

    if movement_magnitude > movement_limit and distance < 300:
        print("ALARM")
    else:
        print("OK")

    time.sleep(0.1)