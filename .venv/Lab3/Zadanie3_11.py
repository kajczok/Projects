from gpiozero import AngularServo, LED
from time import sleep

led = LED(23)
servo = AngularServo(24, min_angle=-90, max_angle=90)

wolnosc = 0.1
for kat in range(-90, 91):
	servo.angle = kat
	sleep(wolnosc)

for kat in range(90, -91, -1):
	servo.angle = kat
	sleep(wolnosc)
