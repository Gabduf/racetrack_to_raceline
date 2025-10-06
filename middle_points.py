from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from image_to_track_edges import ImageToTrackEdges
import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'
import cv2
import numpy as np
import matplotlib.pyplot as plt
import yaml

def generate_raceline(inner_edge, outer_edge, num_points=500, plot=True):
    """
    Generate a raceline / centerline from inner and outer track edges.
    """
    
    def resample_contour(contour, num_points):
        if not np.allclose(contour[0], contour[-1]):
            contour = np.vstack([contour, contour[0]])
        dists = np.sqrt(np.sum(np.diff(contour, axis=0)**2, axis=1))
        cumulative = np.insert(np.cumsum(dists), 0, 0)
        total_length = cumulative[-1]
        t = cumulative / total_length
        fx = interp1d(t, contour[:,0], kind='cubic')
        fy = interp1d(t, contour[:,1], kind='cubic')
        t_new = np.linspace(0, 1, num_points, endpoint=False)
        return np.stack([fx(t_new), fy(t_new)], axis=1)
    
    inner_resampled = resample_contour(inner_edge, num_points)
    outer_tree = cKDTree(outer_edge)
    distances, indices = outer_tree.query(inner_resampled)
    outer_corresponding = outer_edge[indices]
    centerline = (inner_resampled + outer_corresponding) / 2
    centerline_smooth = resample_contour(centerline, num_points)
    
    if plot:
        plt.figure(figsize=(12,8))
        plt.plot(outer_edge[:,0], outer_edge[:,1], 'r-', label='Outer Edge', linewidth=2, alpha=0.6)
        plt.plot(inner_edge[:,0], inner_edge[:,1], 'b-', label='Inner Edge', linewidth=2, alpha=0.6)
        plt.plot(centerline_smooth[:,0], centerline_smooth[:,1], 'g-', label='Raceline', linewidth=3)
        for i in range(0, num_points, num_points//20):
            plt.plot([inner_resampled[i,0], outer_corresponding[i,0]], 
                     [inner_resampled[i,1], outer_corresponding[i,1]], 
                     'k--', alpha=0.2, linewidth=0.5)
        plt.gca().invert_yaxis()
        plt.axis('equal')
        plt.legend()
        plt.title('Race Track with Generated Centerline')
        plt.tight_layout()
        plt.show()
    
    return centerline_smooth

def save_raceline_to_file(raceline, filename="raceline.txt"):
    with open(filename, 'w') as f:
        for point in raceline:
            f.write(f"{point[0]:.6f}, {point[1]:.6f}\n")
    print(f"Raceline saved to {filename}")

def pixel_to_world(edge, resolution, origin, image_height):
    """Convert (N,2) pixel coordinates to world coordinates using YAML config"""
    x_pix = edge[:,0]
    y_pix = edge[:,1]
    x_world = origin[0] + x_pix * resolution
    y_world = origin[1] + (image_height - y_pix - 1) * resolution
    return np.column_stack([x_world, y_world])

if __name__ == "__main__":
    # -------------------
    # Load YAML config
    # -------------------
    MAP_YAML = 'Spielberg_map.yaml'
    with open(MAP_YAML, 'r') as f:
        map_data = yaml.safe_load(f)

    RESOLUTION = map_data['resolution']
    ORIGIN = map_data['origin']   # [x, y, theta]
    # Resolve image path relative to YAML
    map_dir = os.path.dirname(MAP_YAML) or '.'
    IMAGE_PATH = os.path.join(map_dir, map_data['image'])

    # Determine image height from the actual image file if not present in YAML
    img_tmp = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    if img_tmp is None:
        raise RuntimeError(f"Could not load image at {IMAGE_PATH}")
    IMAGE_HEIGHT = img_tmp.shape[0]
    
    # -------------------
    # Get edges in pixels
    # -------------------
    img_to_track = ImageToTrackEdges(IMAGE_PATH)
    track_edges_px = img_to_track.get_track_edges()

    # Expect at least two detected edges; if more, select the two longest
    if len(track_edges_px) < 2:
        raise RuntimeError(f"Expected at least 2 track edges, found {len(track_edges_px)}")

    if len(track_edges_px) > 2:
        # compute perimeters and select 2 longest
        lengths = []
        for edge in track_edges_px:
            l = np.sum(np.sqrt(np.sum(np.diff(edge, axis=0)**2, axis=1)))
            lengths.append(l)
        idxs = np.argsort(lengths)[::-1][:2]
        outer_edge_px = track_edges_px[idxs[0]]
        inner_edge_px = track_edges_px[idxs[1]]
    else:
        outer_edge_px, inner_edge_px = track_edges_px[0], track_edges_px[1]
    
    # -------------------
    # Convert to world
    # -------------------
    # Convert to world coordinates
    outer_edge_world = pixel_to_world(outer_edge_px, RESOLUTION, ORIGIN, IMAGE_HEIGHT)
    inner_edge_world = pixel_to_world(inner_edge_px, RESOLUTION, ORIGIN, IMAGE_HEIGHT)

    # Determine which is outer vs inner by perimeter length in world coordinates
    len1 = np.sum(np.sqrt(np.sum(np.diff(outer_edge_world, axis=0)**2, axis=1)))
    len2 = np.sum(np.sqrt(np.sum(np.diff(inner_edge_world, axis=0)**2, axis=1)))
    if len2 > len1:
        # swap so that outer_edge_world is the longer one
        outer_edge_world, inner_edge_world = inner_edge_world, outer_edge_world
    
    print(f"Inner edge: {inner_edge_world.shape}")
    print(f"Outer edge: {outer_edge_world.shape}")

    # -------------------
    # Generate raceline
    # -------------------
    raceline = generate_raceline(inner_edge_world, outer_edge_world, num_points=500, plot=True)
    print(f"Generated raceline with {len(raceline)} points")
    save_raceline_to_file(raceline, filename="raceline_world.csv")
