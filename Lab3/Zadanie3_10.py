from gpiozero import AngularServo, LED
from time import sleep

led = LED(23)
servo = AngularServo(24, min_angle=-90, max_angle=90)
tryb = 1
wolnosc = 0.05

while True:
	if tryb == 1:
		for kat in range(-90, 91):
			servo.angle = kat
			led.on()
			sleep(0.05)
			led.off()
			sleep(0.1)
			sleep(wolnosc)

		tryb = 2
	else:
		for kat in range(90, -91, -1):
			servo.angle = kat
			led.on()
			sleep(0.2)
			led.off()
			sleep(0.2)
			sleep(wolnosc)
		tryb = 1


