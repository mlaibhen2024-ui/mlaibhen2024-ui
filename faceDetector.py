from webcam import Webcam
import pygame as pyg
import skimage as ski
from matplotlib import patches

pyg.init()
screen = pyg.display.set_mode((640, 640))
done = False

# initialize webcam
cam = Webcam(src=0, w=640)
# import training file for classifier
train_file = ski.data.lbp_frontal_face_cascade_filename()
# setting up detector
detector = ski.feature.Cascade(train_file)

for frame in cam:
    # pygame setup loop
    for events in pyg.event.get():
        if events.type == pyg.QUIT:
            done = True

    rotatedFrame = ski.transform.rotate(frame, 90, preserve_range=True)

    # draw image to screen
    pyg.surfarray.blit_array(screen, rotatedFrame)

    # setting up detection
    detected = detector.detect_multi_scale(
        img = frame,
        scale_factor=1.2,
        step_ratio=1.0,
        min_size=(60,60),
        max_size=(400,400)
    )

    # draw rectangle
    for patch in detected:
        pyg.draw.rect(screen, "red", (patch["r"], patch["c"], patch["height"], patch["width"]), width=2)

    pyg.display.flip()

    if done:
        break
