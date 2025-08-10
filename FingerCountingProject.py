import cv2
import time
import os

from numpy.matlib import empty

import HandTrackingModule as htm

wCam,hCam = 380, 250
pTime = 0

cap=cv2.VideoCapture(0)
cap.set(3,wCam)
cap.set(4,hCam)

folderpath = "FingerImg"
myList = os.listdir(folderpath)
print(myList)
overlayList = []
for imPath in myList:
    image = cv2.imread(f'{folderpath}/{imPath}')
    overlayList.append(image)

# print(len(overlayList))

deetctor = htm.handsDetector(detectionCon=0.8)

tipIds = [ 4 , 8 , 12 , 16 ,20]

while True:
    success,img = cap.read()
    img = deetctor.findHand(img)
    lmlist = deetctor.findPosition(img,draw=False)
    # print(lmlist)

    if len(lmlist) != 0:
        fingers = []

        #thumb
        if lmlist[tipIds[0]][1] > lmlist[tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)
        #fingers
        for id in range(1,5):
            if lmlist[tipIds[id]][2]<lmlist[tipIds[id]-2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        # print(fingers)

        totalFingers = fingers.count(1)
        print(totalFingers)
        img[0:200, 0:150] = cv2.resize(overlayList[totalFingers], (150, 200))

    # h, w, _ = overlayList[0].shape
    # img[0:h, 0:w] = overlayList[0]
    # img[0:200,0:150] = cv2.resize(overlayList[0],(150,200))

    cTime=time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    cv2.putText(img,f'FPS:{int(fps)}',(400,70),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),5)

    cv2.imshow('output',img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
