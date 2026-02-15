from keras.preprocessing.image import img_to_array
from keras.models import load_model
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from test import *
from real_time_video import facial_emotion_recognition
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import model_from_json
from imutils import face_utils
from imutils.video import VideoStream
import cv2
import imutils
import dlib
#import pyglet
import pygame
import time
from scipy.spatial import distance as dist
from threading import Thread
import argparse
import os
from lip import lip_distance

app=Flask(__name__)
# Usage of the function
detection_model_path = 'haarcascade_files/haarcascade_frontalface_default.xml'
emotion_model_path = 'models/_mini_XCEPTION.102-0.66.hdf5'
EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/main')
def main():
    return render_template('main.html')


@app.route('/emotion')
def emotion():
    print("Hi")
    facial_emotion_recognition(detection_model_path, emotion_model_path, EMOTIONS)
    return redirect(url_for('main'))
@app.route('/drowsiness')
def drowsy():
    print('driver drowsy')



    def sound_alarm(path):
        # play an alarm sound
        #music = pyglet.resource.media('alarm.wav')
        #music.play()
        pygame.mixer.init()
        pygame.mixer.music.load('alarm.wav')
        pygame.mixer.music.play(-1)
        time.sleep(1.0)   
        pygame.mixer.music.stop()
        
        #pyglet.app.run()

    def showImage(img, weight, height):
        screen_res = weight, height
        scale_width = screen_res[0] / img.shape[1]
        scale_height = screen_res[1] / img.shape[0]
        scale = min(scale_width, scale_height)
        window_width = int(img.shape[1] * scale)
        window_height = int(img.shape[0] * scale)

        cv2.namedWindow('dst_rt', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('dst_rt', window_width, window_height)

        cv2.imshow('dst_rt', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def loadModel(model_path, weight_path):
        json_file = open(model_path, 'r')
        loaded_model_json = json_file.read()
        json_file.close()
        model = model_from_json(loaded_model_json)
        # load weights into new model
        model.load_weights(weight_path)
        print("Loaded model from disk")
        # evaluate loaded model on test data
        model.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['accuracy'])
        return model

    def predictImage(img, model):
        img = np.dot(np.array(img, dtype='float32'), [[0.2989], [0.5870], [0.1140]]) / 255
        x = keras_image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        images = np.vstack([x])
        # classes = model.predict_classes(images, batch_size=10)
        prediction=model.predict(images, batch_size=10)
        classes = np.round(prediction).astype(int)
        return classes[0][0]

    def predictFacialLandmark(img, detector):
        img = imutils.resize(img, width=500)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # detect faces in the grayscale image 
        rects = detector(gray, 1)
        return rects

    def readImage(img_path):
        image = cv2.imread(img_path)
        image = imutils.resize(image, width=500)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image, gray

    def drawEyes(eye, image):
        (x, y, w, h) = cv2.boundingRect(np.array([eye]))
        h = int(w)
        y = int(y - h / 2)
        w=int(w)
        x=int(x)
        roi = image[y:y + h, x:x + w]
        roi = imutils.resize(roi, width=24, inter=cv2.INTER_CUBIC)

        return roi

    YAWN_THRESH = 20
    if __name__ == "__main__":
        # Define counter
        COUNTER = 0
        ALARM_ON = False
        MAX_FRAME = 20
        # Load model
        model = loadModel('trained_model\model_1702986159.9859416.json', "trained_model\weight_1702986159.9859416.h5")

        # Predict Facial Landmark
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor('trained_data.dat')

        # grab the indexes of the facial landmarks for the left and
        # right eye, respectively
        (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

        print("[INFO] starting video stream thread...")
        vs = VideoStream(src=0).start()

        # loop over frames from the video stream
        counter = 0
          

        # if the `q` key was pressed, break from the loop and redirect to home page


        while True:
            # grab the frame from the threaded video file stream, resize
            # it, and convert it to grayscale channels)
            frame = vs.read()
            frame = imutils.resize(frame, width=500)

            # detect faces in the grayscale frame
            rects = predictFacialLandmark(img=frame, detector=detector)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # cv2.imwrite('temp/frame/frame{0}.png'.format(counter), frame)
            # loop over the face detections
            for rect in rects:
                counter += 1
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)
                leftEyeRatio = shape[lStart:lEnd]

                leftEye = drawEyes(leftEyeRatio, frame)
                # cv2.imwrite('temp/left/left{0}.png'.format(counter), leftEye)
                classLeft = predictImage(leftEye, model=model)

                rightEyeRatio = shape[rStart:rEnd]
                rightEye = drawEyes(rightEyeRatio, frame)
                # cv2.imwrite('temp/right/right{0}.png'.format(counter), rightEye)
                classRight = predictImage(rightEye, model=model)
                print (classLeft, classRight)
                distance = lip_distance(shape)
                lip = shape[48:60]
                cv2.drawContours(frame, [lip], -1, (0, 255, 0), 1)
                if (distance > YAWN_THRESH):
                                
                    cv2.putText(frame, "Yawn Alert", (50, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    if not ALARM_ON:
                            ALARM_ON = True
                            t = Thread(target=sound_alarm,
                                    args=('alarm.wav',))
                            t.deamon = True
                            t.start()
                
                if classLeft == 0 and classRight == 0:
                    COUNTER += 1
                    cv2.putText(frame, "Closing", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, "NF: {:.2f}".format(COUNTER), (300, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    # if the eyes were closed for a sufficient number of
                    # then sound the alarm
                    if COUNTER >= MAX_FRAME:
            
                        if not ALARM_ON:
                            ALARM_ON = True
                            t = Thread(target=sound_alarm,
                                    args=('alarm.wav',))
                            t.deamon = True
                            t.start()
                        

                        # draw an alarm on the frame
                        
                        cv2.putText(frame, "DROWSY!", (100, 300),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                else:
                    COUNTER = 0
                    ALARM_ON = False
                    cv2.putText(frame, "Opening", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


            # show the frame
                    

            cv2.imshow("Frame", frame)
            key = cv2.waitKey(1) & 0xFF

            # if the `q` key was pressed, break from the loop
            if key == ord("q"):
                break
        cv2.destroyAllWindows()
        vs.stop()

        return redirect(url_for('main'))




   
if __name__ == "__main__":
    app.run(debug=True)
