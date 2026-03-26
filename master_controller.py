#!/usr/bin/env python3
import RPi.GPIO as GPIO
import subprocess
import time
import os
import signal
import sys


# GPIO SETUP

BTN_MAIN = 17
BTN_BACK = 27
HOLD_TIME = 1.2

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(BTN_MAIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
GPIO.setup(BTN_BACK, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)


# AUDIO DEVICE

# USB earphone is permanently configured as hw:4,0 in /etc/asound.conf
AUDIO_DEVICE = "plughw:4,0"


# SPEECH OUTPUT

speech_process = None

def speak(text):
    global speech_process

    print(text)

    # Kill any ongoing speech
    if speech_process is not None:
        try:
            speech_process.kill()
        except Exception:
            pass

    try:
        speech_process = subprocess.Popen(
            ['espeak', '-a', '200', '-s', '165', text, '--stdout'],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )

        subprocess.Popen(
            ['aplay', '-D', AUDIO_DEVICE],
            stdin=speech_process.stdout,
            stderr=subprocess.DEVNULL
        )

        speech_process.stdout.close()
        time.sleep(len(text) * 0.05)  # Rough timing

    except Exception as e:
        print(f"Speech error: {e}")


# BUTTON DETECTION

def wait_press(pin):
    while GPIO.input(pin) == GPIO.LOW:
        time.sleep(0.01)

    start = time.time()

    while GPIO.input(pin) == GPIO.HIGH:
        time.sleep(0.01)

    duration = time.time() - start
    return "hold" if duration > HOLD_TIME else "tap"


# SCRIPT PATHS

BASE          = "/home/pi/Python-3.9.18/yoloo"
INDOOR_ENV    = f"{BASE}/env_in/bin/python"
YOLO_ENV      = f"{BASE}/yolo_env/bin/python"
FACE_ENV      = f"{BASE}/face_env/bin/python"
INDOOR_SCRIPT = f"{BASE}/indoorai.py"
YOLO_SCRIPT   = f"{BASE}/detect.py"
FACE_SCRIPT   = f"{BASE}/face.py"

# Model paths passed as argument to detect.py
MODEL_SPECIALIZED = "best.onnx"
MODEL_OFFLINE     = "yolo11n.pt"


# MODES

# Tap cycles: online -> offline -> face -> specialized -> online ...
MODES = ["online", "offline", "face", "specialized"]


# MAIN LOOP

def main():
    mode_index = 0
    process = None

    speak("Assistant initialized")
    time.sleep(0.5)
    speak(f"{MODES[mode_index]} mode")

    try:
        while True:
            # BACK BUTTON = stop running script
            if GPIO.input(BTN_BACK) == GPIO.HIGH:
                wait_press(BTN_BACK)

                if process is not None:
                    speak("Stopping")
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                        process.wait(timeout=3)
                    except Exception:
                        try:
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                        except Exception:
                            pass
                    process = None
                    time.sleep(0.5)
                    speak(f"{MODES[mode_index]} mode")

            # MAIN BUTTON
            if GPIO.input(BTN_MAIN) == GPIO.HIGH:
                action = wait_press(BTN_MAIN)

                # TAP = change mode (only when no script is running)
                if action == "tap" and process is None:
                    mode_index = (mode_index + 1) % len(MODES)
                    speak(f"{MODES[mode_index]} mode")

                # HOLD = start script for current mode
                elif action == "hold" and process is None:
                    current_mode = MODES[mode_index]

                    if current_mode == "online":
                        speak("Starting assistant")
                        try:
                            process = subprocess.Popen(
                                [INDOOR_ENV, INDOOR_SCRIPT],
                                preexec_fn=os.setsid
                            )
                        except Exception as e:
                            speak("Failed to start")
                            print(f"Error: {e}")
                            process = None

                    elif current_mode == "offline":
                        speak("Starting detection")
                        try:
                            process = subprocess.Popen(
                                [YOLO_ENV, YOLO_SCRIPT, MODEL_OFFLINE],
                                preexec_fn=os.setsid
                            )
                        except Exception as e:
                            speak("Failed to start")
                            print(f"Error: {e}")
                            process = None

                    elif current_mode == "face":
                        speak("Starting face recognition")
                        try:
                            process = subprocess.Popen(
                                [FACE_ENV, FACE_SCRIPT],
                                preexec_fn=os.setsid
                            )
                        except Exception as e:
                            speak("Failed to start")
                            print(f"Error: {e}")
                            process = None

                    elif current_mode == "specialized":
                        speak("Starting specialized detection")
                        try:
                            process = subprocess.Popen(
                                [YOLO_ENV, YOLO_SCRIPT, MODEL_SPECIALIZED],
                                preexec_fn=os.setsid
                            )
                        except Exception as e:
                            speak("Failed to start")
                            print(f"Error: {e}")
                            process = None

            # Check if process died on its own
            if process is not None and process.poll() is not None:
                speak("Script stopped")
                process = None
                time.sleep(0.5)
                speak(f"{MODES[mode_index]} mode")

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nExiting...")

    finally:
        if process is not None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except Exception:
                pass
        GPIO.cleanup()

if __name__ == "__main__":
    main()
