import sys
import os

path = '/home/fatoumatabahaims/Projet1_CV_Classification_Image'
if path not in sys.path:
    sys.path.insert(0, path)

from app import app as application