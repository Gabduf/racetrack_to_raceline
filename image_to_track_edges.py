import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'

import cv2
import numpy as np
import matplotlib.pyplot as plt

class ImageToTrackEdges:
    def __init__(self, image_path):
        self.image_path = image_path
        self.contours = None
        self.hierarchy = None

    def __process_image(self):
        img = cv2.imread(self.image_path, cv2.IMREAD_GRAYSCALE)
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        self.contours = contours
        # Remove useless dimension for easier processing
        self.hierarchy = hierarchy.reshape(-1, hierarchy.shape[-1])  

    def get_track_edges(self):
        self.__process_image()
        
        if self.contours is None or self.hierarchy is None:
            raise ValueError("Image not processed. Call process_image() first.")

        track_edges_index_to_remove = []
        # Remove edges that correspond to the outer border of the image
        for i, h in enumerate(self.hierarchy):
            next_idx, prev_idx, first_child_idx, parent_idx = h
            if parent_idx == -1:
                track_edges_index_to_remove.append(i)

        outside_border_index = 0
        inside_border_index = 0
        highest_in_hierarchy_level = 0
        lowest_in_hierarchy_level = 5
        for i, h in enumerate(self.hierarchy):
            next_idx, prev_idx, first_child_idx, parent_idx = h
            
            if parent_idx > highest_in_hierarchy_level:
                highest_in_hierarchy_level = parent_idx
                outside_border_index = i
            
            if parent_idx < lowest_in_hierarchy_level and parent_idx != -1:
                lowest_in_hierarchy_level = parent_idx
                inside_border_index = i
            
            # Remove image border contours
            if parent_idx == -1:
                track_edges_index_to_remove.append(i)
        
        track_edges_index_to_remove.append(outside_border_index)
        track_edges_index_to_remove.append(inside_border_index) 
        
        track_edges = []
        for cnt in self.contours:
            coords = cnt.reshape(-1, 2)
            track_edges.append(coords)

        track_edges = [edge for i, edge in enumerate(track_edges) if i not in track_edges_index_to_remove]

        return track_edges

    def plot_track_edges(self):
        track_edges = self.get_track_edges()
        for edge in track_edges:
            plt.plot(edge[:, 0], edge[:, 1])

        plt.gca().invert_yaxis()  # Because image coordinates have (0,0) at top-left
        plt.show()

if __name__ == "__main__":
    image_path = 'Spielberg_map.png' 
    img_to_track = ImageToTrackEdges(image_path)
    img_to_track.plot_track_edges()